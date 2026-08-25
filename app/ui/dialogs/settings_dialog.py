"""Application preferences.

Scope: everything edited here belongs to the *installation* and is persisted
through :class:`app.settings.Settings`. Project-scoped values (schema, model
presets, export options) are edited by their own managers.

Two design decisions are worth stating because they are not obvious from the
code:

* **Changes are staged.** Every editor writes into ``_staged`` and nothing
  reaches ``QSettings`` until *Apply* or *OK*. Cancel therefore genuinely
  cancels, which is what a preferences dialog is expected to do.
* **Theme and UI scale are the two exceptions.** You cannot judge a theme from
  a combo box, so those two preview live and are rolled back on Cancel. The
  dialog remembers the values it started with and re-emits them on reject.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Final, Mapping

from PyQt6.QtCore import (
    QObject,
    QRunnable,
    QSignalBlocker,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import QDesktopServices, QKeySequence
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    MAX_AI_HISTORY_ENTRIES,
    MAX_AUTOSAVE_INTERVAL_SECONDS,
    MAX_BATCH_CONCURRENCY,
    MIN_AUTOSAVE_INTERVAL_SECONDS,
    Severity,
    ThemeMode,
)
from app.services.dataset_service import DatasetService
from app.settings import (
    DEFAULT_SHORTCUTS,
    LOG_LEVELS,
    SHORTCUT_GROUPS,
    SHORTCUT_LABELS,
    Settings,
)
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    Card,
    IconButton,
    KeyValueRow,
    SectionHeader,
    Separator,
    set_property,
)
from app.utils.logging import configure_logging, get_logger, log_file_path
from app.utils.paths import cache_dir, ensure_dir, human_size

logger = get_logger(__name__)

__all__ = [
    "SettingsDialog",
    "KeySequenceEdit",
    "SETTINGS_SECTIONS",
    "FALLBACK_PREFERENCES",
    "read_preference",
    "write_preference",
    "canonical_sequence",
    "portable_sequence",
    "shortcut_conflicts",
]

#: Section titles, in sidebar order. Public so the main window can deep-link
#: into a page (``SettingsDialog.show_section("Keyboard")``).
SETTINGS_SECTIONS: Final[tuple[str, ...]] = (
    "General",
    "Appearance",
    "Dataset",
    "Annotations",
    "Models",
    "AI",
    "Keyboard",
    "Autosave",
    "Advanced",
)

_SECTION_ICONS: Final[dict[str, str]] = {
    "General": "settings",
    "Appearance": "theme",
    "Dataset": "image",
    "Annotations": "box",
    "Models": "server",
    "AI": "ai",
    "Keyboard": "keyboard",
    "Autosave": "save",
    "Advanced": "code",
}

#: Preferences this dialog needs that :class:`app.settings.Settings` does not
#: (yet) expose as a property, mapped to ``(QSettings key, default)``.
#:
#: They are read and written through :func:`read_preference` /
#: :func:`write_preference`, which prefer a real ``Settings`` property whenever
#: one exists. The day ``Settings`` grows ``import_include_subfolders`` the
#: dialog switches over with no edit here, and the stray keys below simply stop
#: being consulted.
FALLBACK_PREFERENCES: Final[dict[str, tuple[str, Any]]] = {
    "import_include_subfolders": ("import/include_subfolders", True),
    "import_compute_hashes": ("import/compute_hashes", False),
    "ai_history_limit": ("ai/history_limit", MAX_AI_HISTORY_ENTRIES),
}

_TRUE_TOKENS: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on", "t", "y"})
_FALSE_TOKENS: Final[frozenset[str]] = frozenset({"0", "false", "no", "off", "f", "n"})


# ---------------------------------------------------------------------------
# Preference access
# ---------------------------------------------------------------------------


def _coerce_like(raw: Any, default: Any) -> Any:
    """Coerce a raw ``QSettings`` value to the type of ``default``.

    QSettings hands back strings on the registry and INI backends, so a stored
    ``"false"`` must not evaluate truthy.
    """
    if raw is None:
        return default
    try:
        if isinstance(default, bool):
            if isinstance(raw, bool):
                return raw
            token = str(raw).strip().casefold()
            if token in _TRUE_TOKENS:
                return True
            if token in _FALSE_TOKENS:
                return False
            return default
        if isinstance(default, int):
            return int(float(str(raw).strip()))
        if isinstance(default, float):
            return float(str(raw).strip())
        text = str(raw)
        return text if text else default
    except (TypeError, ValueError):
        return default


def _property_of(settings: Settings, name: str) -> property | None:
    descriptor = getattr(type(settings), name, None)
    return descriptor if isinstance(descriptor, property) else None


def read_preference(settings: Settings, name: str) -> Any:
    """Read a preference by property name, falling back to a raw key.

    Never raises: a corrupt store yields the documented default.
    """
    descriptor = _property_of(settings, name)
    if descriptor is not None:
        try:
            return getattr(settings, name)
        except Exception as exc:  # noqa: BLE001 - a bad value must not kill the dialog
            logger.warning("Could not read preference %s: %s", name, exc)
    key, default = FALLBACK_PREFERENCES.get(name, ("", None))
    if not key:
        return default
    try:
        return _coerce_like(settings.backend.value(key, None), default)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read preference %s: %s", name, exc)
        return default


def write_preference(settings: Settings, name: str, value: Any) -> None:
    """Persist a preference by property name, falling back to a raw key."""
    descriptor = _property_of(settings, name)
    if descriptor is not None and descriptor.fset is not None:
        try:
            setattr(settings, name, value)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Rejected value %r for preference %s: %s", value, name, exc)
        return
    key, _default = FALLBACK_PREFERENCES.get(name, ("", None))
    if not key:
        logger.debug("Ignoring unknown preference %r", name)
        return
    try:
        settings.backend.setValue(key, value)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not write preference %s: %s", name, exc)


# ---------------------------------------------------------------------------
# Shortcut helpers
# ---------------------------------------------------------------------------


def portable_sequence(sequence: str) -> str:
    """Qt's own spelling of a key sequence.

    ``QKeySequence`` renders some keys differently from the way
    :data:`app.settings.DEFAULT_SHORTCUTS` spells them - ``Delete`` comes back
    as ``Del`` - so the text a :class:`KeySequenceEdit` reports and the stored
    default can differ character by character while naming the same key.
    Comparing the raw strings would mark the dialog dirty (and write a
    pointless override) the moment the user tabbed past the field.

    Text Qt cannot parse is returned unchanged, so an override left behind by a
    renamed action still round-trips.
    """
    text = str(sequence or "").strip()
    if not text:
        return ""
    try:
        rendered = QKeySequence(text).toString(QKeySequence.SequenceFormat.PortableText)
    except Exception:  # noqa: BLE001 - a malformed stored value must not raise
        return text
    return rendered or text


def canonical_sequence(sequence: str) -> str:
    """Comparison key for a key sequence.

    Extends the private helper in :mod:`app.settings`: case and whitespace
    around ``+`` are irrelevant to Qt, so ``Ctrl+Shift+Z`` and
    ``ctrl + shift + z`` are the same binding - and so are ``Delete`` and
    ``Del``, which is why the text goes through :func:`portable_sequence`
    first.
    """
    return "+".join(
        part.strip() for part in portable_sequence(sequence).split("+")
    ).casefold()


def shortcut_conflicts(mapping: Mapping[str, str]) -> dict[str, list[str]]:
    """``{sequence: [action_id, ...]}`` for sequences bound more than once.

    :meth:`app.settings.Settings.shortcut_conflicts` answers the same question
    for the *persisted* bindings. This dialog stages its edits, so it needs the
    identical rule applied to an in-memory map; mirroring that implementation
    exactly is what keeps the two answers in step.
    """
    by_sequence: dict[str, tuple[str, list[str]]] = {}
    for action_id, sequence in sorted(mapping.items()):
        if not sequence:
            continue
        canonical = canonical_sequence(sequence)
        display, actions = by_sequence.setdefault(canonical, (sequence, []))
        actions.append(action_id)
    return {
        display: actions for display, actions in by_sequence.values() if len(actions) > 1
    }


def _action_label(action_id: str) -> str:
    return SHORTCUT_LABELS.get(action_id, action_id.replace("_", " ").capitalize())


# ---------------------------------------------------------------------------
# Key capture widget
# ---------------------------------------------------------------------------


class KeySequenceEdit(QKeySequenceEdit):
    """Single-chord key capture with a stable text contract.

    ``QKeySequenceEdit`` records up to four chords by default, which produces
    bindings that no menu action will ever match. One chord is what a shortcut
    editor actually means, so that is all this accepts.

    Emits :attr:`sequenceEdited` with portable text (``""`` when cleared) as
    soon as the value settles, so the dialog can re-check conflicts live.
    """

    sequenceEdited = pyqtSignal(str)

    _HINT: Final[str] = (
        "Press the key combination to assign, or clear the field to leave the "
        "action unbound."
    )

    def __init__(self, sequence: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        try:
            self.setMaximumSequenceLength(1)
        except (AttributeError, TypeError):  # pragma: no cover - older Qt
            logger.debug("QKeySequenceEdit.setMaximumSequenceLength unavailable")
        self.setClearButtonEnabled(True)
        self.setToolTip(self._HINT)
        self.set_sequence_text(sequence)
        self.keySequenceChanged.connect(self._on_changed)
        self.editingFinished.connect(self._emit_current)

    # -- value --------------------------------------------------------------

    def sequence_text(self) -> str:
        """Portable text of the captured chord (``""`` when unbound)."""
        return self.keySequence().toString(QKeySequence.SequenceFormat.PortableText)

    def set_sequence_text(self, sequence: str) -> None:
        """Load a value without emitting :attr:`sequenceEdited`."""
        with QSignalBlocker(self):
            self.setKeySequence(QKeySequence(sequence or ""))

    # -- conflict state -----------------------------------------------------

    def set_conflicted(self, conflicted: bool, reason: str = "") -> None:
        """Flag the field as clashing with another binding.

        The red border comes from the global stylesheet's
        ``QLineEdit[state="invalid"]`` rule applied to the internal editor, so
        no colour is spelled out here.
        """
        inner = self.findChild(QLineEdit)
        if inner is not None:
            set_property(inner, "state", "invalid" if conflicted else "")
        self.setToolTip(reason if (conflicted and reason) else self._HINT)

    # -- internals ----------------------------------------------------------

    def _on_changed(self, _sequence: QKeySequence) -> None:
        self._emit_current()

    def _emit_current(self) -> None:
        try:
            self.sequenceEdited.emit(self.sequence_text())
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Key sequence change could not be applied: %s", exc)


# ---------------------------------------------------------------------------
# Background cache probe
# ---------------------------------------------------------------------------


class _CacheProbeRelay(QObject):
    """Marshals a worker-thread result back onto the GUI thread."""

    measured = pyqtSignal(int, int)  # total bytes, file count

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        #: Raised from the GUI thread when the dialog closes. A plain attribute
        #: is enough: one writer, one reader, and a stale read only costs one
        #: more directory entry before the walk stops.
        self.cancelled = False


class _CacheProbeTask(QRunnable):
    """Walks the on-disk cache folder off the GUI thread.

    A directory walk can stall for seconds on a cold or networked profile
    directory, which is exactly the kind of thing that must never happen on the
    main thread.
    """

    def __init__(self, folder: Path, relay: _CacheProbeRelay) -> None:
        super().__init__()
        self._folder = folder
        self._relay = relay
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D102 - QRunnable entry point
        total = 0
        files = 0
        try:
            for root, _dirs, names in os.walk(self._folder):
                if self._relay.cancelled:
                    return
                for name in names:
                    try:
                        total += os.path.getsize(os.path.join(root, name))
                        files += 1
                    except OSError:
                        continue
        except Exception as exc:  # noqa: BLE001 - a probe must never crash the app
            logger.debug("Cache probe failed for %s: %s", self._folder, exc)
        if self._relay.cancelled:
            return
        try:
            self._relay.measured.emit(total, files)
        except RuntimeError:  # pragma: no cover - dialog already destroyed
            pass


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class SettingsDialog(QDialog):
    """Sidebar-driven preferences for the whole application.

    Signals let the application react without this dialog reaching into it:
    the app owns the :class:`~app.ui.theme.ThemeManager`, the toast manager and
    the image caches, and only it knows how to re-apply them.
    """

    #: Emitted after preferences are committed (Apply, OK, or a reset).
    settingsChanged = pyqtSignal()
    #: Live theme preview / rollback. Carries a :class:`ThemeMode`.
    themeChangeRequested = pyqtSignal(object)
    #: Live UI-scale preview / rollback, 0.75 - 2.0.
    uiScaleChangeRequested = pyqtSignal(float)
    #: Emitted when the keyboard bindings were changed and committed.
    shortcutsChanged = pyqtSignal()
    #: The user asked to drop caches; the app should also clear in-memory ones.
    clearCachesRequested = pyqtSignal()
    #: The project's AI history was emptied.
    aiHistoryCleared = pyqtSignal()

    #: Slider works in whole percent; floats and QSlider do not mix.
    _SCALE_MIN_PERCENT: Final[int] = 75
    _SCALE_MAX_PERCENT: Final[int] = 200

    def __init__(
        self,
        settings: Settings,
        service: DatasetService,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._service = service
        self._tokens = tokens

        #: Staged ``{preference name: value}``; committed on Apply/OK only.
        self._staged: dict[str, Any] = {}
        #: Staged ``{action id: key sequence}``.
        self._staged_shortcuts: dict[str, str] = {}
        #: Callables that reload one editor from the store (used after a reset).
        self._reloaders: list[Callable[[], None]] = []
        self._shortcut_editors: dict[str, KeySequenceEdit] = {}
        self._shortcut_markers: dict[str, QLabel] = {}
        #: Rebuilt wholesale by :meth:`_rebuild_shortcut_rows`, so these are kept
        #: apart from ``_icon_refreshers`` (which is append-only for the widgets
        #: that live as long as the dialog).
        self._shortcut_reset_buttons: dict[str, IconButton] = {}

        # Values to restore if the dialog is cancelled after a live preview.
        self._initial_theme: ThemeMode = ThemeMode(read_preference(settings, "theme_mode"))
        self._initial_scale: float = float(read_preference(settings, "ui_scale"))

        self._pages: dict[str, QWidget] = {}
        self._icon_refreshers: list[Callable[[], None]] = []

        self._scale_timer = QTimer(self)
        self._scale_timer.setSingleShot(True)
        self._scale_timer.setInterval(160)
        self._scale_timer.timeout.connect(self._emit_scale_preview)

        self._probe_pool = QThreadPool(self)
        self._probe_pool.setMaxThreadCount(1)
        self._probe_relay = _CacheProbeRelay(self)
        self._probe_relay.measured.connect(
            self._on_cache_measured, Qt.ConnectionType.QueuedConnection
        )

        self.setWindowTitle("Preferences")
        self.setModal(True)
        self.setMinimumSize(QSize(860, 600))
        self.resize(QSize(980, 680))

        self._build_ui()
        self._load_shortcuts()
        self._sync_dependencies()
        self._update_button_state()
        self._refresh_cache_size()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette after a live theme switch."""
        self._tokens = tokens
        for refresh in self._icon_refreshers:
            try:
                refresh()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Icon refresh failed: %s", exc)
        for button in self._shortcut_reset_buttons.values():
            try:
                button.refresh_icon(self._tokens.text_secondary)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Icon refresh failed: %s", exc)
        self._update_conflicts()

    def show_section(self, section: str) -> None:
        """Select a sidebar section by title; unknown titles are ignored."""
        if section in self._pages:
            index = SETTINGS_SECTIONS.index(section)
            self._sidebar.setCurrentRow(index)

    def has_pending_changes(self) -> bool:
        """True when something is staged but not yet committed."""
        return bool(self._staged) or self._shortcuts_dirty()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)

        # The sidebar sits in its own inset so the stylesheet's rounded list
        # border reads as a navigation card rather than as a stray box jammed
        # against the window edge.
        sidebar_host = QWidget(self)
        sidebar_layout = QVBoxLayout(sidebar_host)
        sidebar_layout.setContentsMargins(12, 12, 8, 12)
        sidebar_layout.setSpacing(0)
        self._sidebar = QListWidget(sidebar_host)
        self._sidebar.setObjectName("SettingsSidebar")
        self._sidebar.setFixedWidth(186)
        self._sidebar.setIconSize(QSize(18, 18))
        self._sidebar.setSpacing(2)
        self._sidebar.setUniformItemSizes(True)
        self._sidebar.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        sidebar_layout.addWidget(self._sidebar)
        body.addWidget(sidebar_host)

        self._stack = QStackedWidget(self)
        body.addWidget(self._stack, 1)

        builders: dict[str, Callable[[], QWidget]] = {
            "General": self._build_general_page,
            "Appearance": self._build_appearance_page,
            "Dataset": self._build_dataset_page,
            "Annotations": self._build_annotations_page,
            "Models": self._build_models_page,
            "AI": self._build_ai_page,
            "Keyboard": self._build_keyboard_page,
            "Autosave": self._build_autosave_page,
            "Advanced": self._build_advanced_page,
        }
        for title in SETTINGS_SECTIONS:
            page = builders[title]()
            self._pages[title] = page
            self._stack.addWidget(page)
            item = QListWidgetItem(title, self._sidebar)
            glyph = _SECTION_ICONS.get(title, "settings")
            item.setIcon(icon(glyph, size=18, color=self._tokens.text_secondary))
            item.setSizeHint(QSize(0, 34))
            self._register_icon(
                lambda it=item, g=glyph: it.setIcon(
                    icon(g, size=18, color=self._tokens.text_secondary)
                )
            )
        self._sidebar.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._sidebar.setCurrentRow(0)

        outer.addWidget(Separator(self))

        footer = QHBoxLayout()
        footer.setContentsMargins(16, 10, 16, 12)
        footer.setSpacing(8)

        self._status = QLabel("", self)
        self._status.setProperty("role", "muted")
        footer.addWidget(self._status, 1)

        self._buttons = QDialogButtonBox(self)
        self._ok_button = self._buttons.addButton(
            "OK", QDialogButtonBox.ButtonRole.AcceptRole
        )
        # QDialogButtonBox has already polished the button it just handed back,
        # so a bare setProperty() would never be re-evaluated by the stylesheet.
        set_property(self._ok_button, "variant", "primary")
        self._ok_button.setDefault(True)
        self._cancel_button = self._buttons.addButton(
            "Cancel", QDialogButtonBox.ButtonRole.RejectRole
        )
        self._apply_button = self._buttons.addButton(
            "Apply", QDialogButtonBox.ButtonRole.ApplyRole
        )
        self._apply_button.setToolTip("Save these changes without closing the dialog.")
        self._ok_button.clicked.connect(self._on_ok)
        self._cancel_button.clicked.connect(self.reject)
        self._apply_button.clicked.connect(self._on_apply)
        footer.addWidget(self._buttons, 0)

        outer.addLayout(footer)

    # -- page scaffolding ---------------------------------------------------

    def _new_page(self, title: str, subtitle: str) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget(self._stack)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        head = QVBoxLayout()
        head.setContentsMargins(20, 16, 20, 10)
        head.setSpacing(2)
        heading = QLabel(title, page)
        heading.setProperty("role", "subheading")
        head.addWidget(heading)
        if subtitle:
            caption = QLabel(subtitle, page)
            caption.setProperty("role", "muted")
            caption.setWordWrap(True)
            head.addWidget(caption)
        outer.addLayout(head)
        outer.addWidget(Separator(page))

        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        host = QWidget(scroll)
        body = QVBoxLayout(host)
        body.setContentsMargins(20, 16, 20, 20)
        body.setSpacing(12)
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)
        return page, body

    @staticmethod
    def _card(body: QVBoxLayout, title: str) -> QVBoxLayout:
        card = Card(margins=(16, 8, 16, 16), spacing=10)
        card.add(SectionHeader(title, card))
        body.addWidget(card)
        return card.body()

    @staticmethod
    def _paragraph(layout: QVBoxLayout, text: str, *, muted: bool = False) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "muted" if muted else "caption")
        label.setWordWrap(True)
        layout.addWidget(label)
        return label

    @staticmethod
    def _row(layout: QVBoxLayout, title: str, widget: QWidget, hint: str = "") -> QWidget:
        """A label/description pair on the left, one control on the right."""
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)

        texts = QVBoxLayout()
        texts.setContentsMargins(0, 0, 0, 0)
        texts.setSpacing(2)
        name = QLabel(title)
        name.setWordWrap(True)
        texts.addWidget(name)
        if hint:
            caption = QLabel(hint)
            caption.setProperty("role", "muted")
            caption.setWordWrap(True)
            texts.addWidget(caption)
        row.addLayout(texts, 1)
        row.addWidget(widget, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(holder)
        return holder

    @staticmethod
    def _check_row(layout: QVBoxLayout, box: QCheckBox, hint: str = "") -> None:
        layout.addWidget(box)
        if hint:
            caption = QLabel(hint)
            caption.setProperty("role", "muted")
            caption.setWordWrap(True)
            caption.setContentsMargins(23, 0, 0, 4)
            layout.addWidget(caption)

    def _register_icon(self, refresher: Callable[[], None]) -> None:
        self._icon_refreshers.append(refresher)

    # -- editor binding -----------------------------------------------------

    def _stage(self, name: str, value: Any) -> None:
        """Record a pending change and refresh the footer state."""
        self._staged[name] = value
        self._update_button_state()

    def _bind_check(self, name: str, text: str) -> QCheckBox:
        box = QCheckBox(text, self)

        def reload() -> None:
            with QSignalBlocker(box):
                box.setChecked(bool(read_preference(self._settings, name)))

        reload()
        self._reloaders.append(reload)
        box.toggled.connect(lambda checked, n=name: self._stage(n, bool(checked)))
        box.toggled.connect(lambda _checked: self._sync_dependencies())
        return box

    def _bind_spin(
        self,
        name: str,
        minimum: int,
        maximum: int,
        *,
        step: int = 1,
        suffix: str = "",
        special_zero: str = "",
        width: int = 130,
    ) -> QSpinBox:
        spin = QSpinBox(self)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setAccelerated(True)
        spin.setFixedWidth(width)
        if suffix:
            spin.setSuffix(suffix)
        if special_zero:
            spin.setSpecialValueText(special_zero)

        def reload() -> None:
            with QSignalBlocker(spin):
                spin.setValue(int(read_preference(self._settings, name)))

        reload()
        self._reloaders.append(reload)
        spin.valueChanged.connect(lambda value, n=name: self._stage(n, int(value)))
        return spin

    def _bind_combo(
        self, name: str, options: list[tuple[str, Any]], *, width: int = 160
    ) -> QComboBox:
        combo = QComboBox(self)
        combo.setFixedWidth(width)
        for label, value in options:
            combo.addItem(label, value)

        def reload() -> None:
            current = read_preference(self._settings, name)
            index = combo.findData(current)
            if index < 0:
                index = 0
            with QSignalBlocker(combo):
                combo.setCurrentIndex(index)

        reload()
        self._reloaders.append(reload)
        combo.currentIndexChanged.connect(
            lambda _index, c=combo, n=name: self._stage(n, c.currentData())
        )
        return combo

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _build_general_page(self) -> QWidget:
        page, body = self._new_page(
            "General", "How the application behaves when it starts and while you work."
        )

        startup = self._card(body, "Startup")
        self._restore_project = self._bind_check(
            "restore_last_project", "Reopen the last project on startup"
        )
        self._check_row(
            startup,
            self._restore_project,
            "When off, the application starts on the welcome screen.",
        )

        editing = self._card(body, "Editing")
        self._confirm_delete = self._bind_check(
            "confirm_annotation_delete", "Confirm before deleting an annotation"
        )
        self._check_row(
            editing,
            self._confirm_delete,
            "Deleting is undoable either way; the prompt is a second pair of eyes.",
        )
        self._validate_export = self._bind_check(
            "validate_before_export", "Validate the dataset before exporting"
        )
        self._check_row(
            editing,
            self._validate_export,
            "Errors are reported first so a broken record never reaches a training run.",
        )

        toasts = self._card(body, "Notifications")
        self._show_toasts = self._bind_check(
            "show_toasts", "Show toast notifications"
        )
        self._check_row(
            toasts,
            self._show_toasts,
            "Transient confirmations in the corner of the window. Errors are always "
            "shown somewhere, even with toasts off.",
        )
        self._toast_duration = self._bind_spin(
            "toast_duration_ms", 500, 30000, step=250, suffix=" ms"
        )
        self._row(
            toasts,
            "Toast duration",
            self._toast_duration,
            "How long a notification stays on screen before it fades.",
        )

        body.addStretch(1)
        return page

    def _build_appearance_page(self) -> QWidget:
        page, body = self._new_page(
            "Appearance", "Theme and sizing. These two preview immediately."
        )

        theme = self._card(body, "Theme")
        self._theme_combo = QComboBox(self)
        self._theme_combo.setFixedWidth(160)
        for mode in (ThemeMode.DARK, ThemeMode.LIGHT):
            self._theme_combo.addItem(mode.label, mode)
        self._reload_theme_combo()
        self._reloaders.append(self._reload_theme_combo)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_selected)
        self._row(
            theme,
            "Colour theme",
            self._theme_combo,
            "Applied straight away so you can see it. Cancel restores the theme "
            "you started with.",
        )

        scale = self._card(body, "Interface scale")
        scale_row = QWidget()
        scale_layout = QHBoxLayout(scale_row)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        scale_layout.setSpacing(8)
        self._scale_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._scale_slider.setRange(self._SCALE_MIN_PERCENT, self._SCALE_MAX_PERCENT)
        self._scale_slider.setSingleStep(5)
        self._scale_slider.setPageStep(25)
        self._scale_slider.setTickInterval(25)
        self._scale_slider.setTickPosition(QSlider.TickPosition.NoTicks)
        self._scale_slider.setMinimumWidth(220)
        self._scale_value = QLabel("100%", self)
        self._scale_value.setFixedWidth(48)
        self._scale_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        reset_scale = QPushButton("Reset", self)
        reset_scale.setProperty("variant", "ghost")
        reset_scale.setToolTip("Return the interface scale to 100%.")
        reset_scale.clicked.connect(lambda: self._scale_slider.setValue(100))
        scale_layout.addWidget(self._scale_slider, 1)
        scale_layout.addWidget(self._scale_value)
        scale_layout.addWidget(reset_scale)
        self._reload_scale_slider()
        self._reloaders.append(self._reload_scale_slider)
        self._scale_slider.valueChanged.connect(self._on_scale_slider)
        self._row(
            scale,
            "Scale",
            scale_row,
            "Multiplies fonts, spacing and control heights across the whole "
            "application. Between 75% and 200%.",
        )

        thumbs = self._card(body, "Thumbnails")
        self._thumbnail_size = self._bind_spin(
            "thumbnail_size", 48, 512, step=8, suffix=" px"
        )
        self._row(
            thumbs,
            "Thumbnail size",
            self._thumbnail_size,
            "Edge length of the image tiles in the dataset browser. Takes effect "
            "for thumbnails generated from now on.",
        )

        body.addStretch(1)
        return page

    def _build_dataset_page(self) -> QWidget:
        page, body = self._new_page(
            "Dataset", "Thumbnail memory and the defaults new imports start from."
        )

        cache = self._card(body, "Thumbnail cache")
        self._thumbnail_cache = self._bind_spin(
            "thumbnail_cache_limit",
            0,
            100_000,
            step=128,
            suffix=" images",
            special_zero="Disabled",
        )
        self._row(
            cache,
            "Keep in memory",
            self._thumbnail_cache,
            "How many decoded thumbnails stay resident. Higher means smoother "
            "scrolling and more memory; 0 disables the cache entirely.",
        )

        imports = self._card(body, "Import defaults")
        self._paragraph(
            imports,
            "Starting values for the import dialog. You can still change them "
            "for any individual import.",
            muted=True,
        )
        self._include_subfolders = self._bind_check(
            "import_include_subfolders", "Include subfolders by default"
        )
        self._check_row(
            imports,
            self._include_subfolders,
            "Walks the whole tree under a dropped or chosen folder.",
        )
        self._compute_hashes = self._bind_check(
            "import_compute_hashes", "Compute image hashes on import"
        )
        self._check_row(
            imports,
            self._compute_hashes,
            "Needed for duplicate detection in the statistics panel. It reads "
            "every file once, so a large import takes noticeably longer.",
        )

        body.addStretch(1)
        return page

    def _build_annotations_page(self) -> QWidget:
        page, body = self._new_page(
            "Annotations", "What the canvas draws while you are annotating."
        )

        canvas = self._card(body, "Canvas")
        self._canvas_grid = self._bind_check("canvas_show_grid", "Show alignment grid")
        self._check_row(
            canvas, self._canvas_grid, "A faint grid over the image to line boxes up."
        )
        self._canvas_labels = self._bind_check(
            "canvas_show_labels", "Show label badges on boxes"
        )
        self._check_row(
            canvas,
            self._canvas_labels,
            "Draws each box's label above it. Turn off on dense images where the "
            "badges hide the pixels.",
        )

        helpers = self._card(body, "Helper views")
        self._minimap = self._bind_check("minimap_enabled", "Show the minimap")
        self._check_row(
            helpers,
            self._minimap,
            "An overview thumbnail with the current viewport, for navigating "
            "while zoomed in.",
        )
        self._crop_viewer = self._bind_check(
            "crop_viewer_enabled", "Show the crop viewer"
        )
        self._check_row(
            helpers,
            self._crop_viewer,
            "A magnified view of the selected box, so you can check a tight crop "
            "without zooming the canvas.",
        )

        body.addStretch(1)
        return page

    def _build_models_page(self) -> QWidget:
        page, body = self._new_page(
            "Models", "Defaults for how requests are sent to an inference server."
        )

        batch = self._card(body, "Batch analysis")
        self._batch_concurrency = self._bind_spin(
            "batch_concurrency", 1, MAX_BATCH_CONCURRENCY, suffix=" requests"
        )
        self._row(
            batch,
            "Default concurrency",
            self._batch_concurrency,
            "How many images a batch run has in flight at once. A local "
            "llama.cpp server usually serves one at a time, so raising this only "
            "helps against a server built for parallel requests. New projects "
            "inherit this value; existing projects keep their own.",
        )

        vision = self._card(body, "Vision payload")
        self._paragraph(
            vision,
            "Images are re-encoded as JPEG and downscaled before they are sent. "
            "A vision model resizes the frame to its own fixed tile grid anyway, "
            "so sending full-resolution pixels only inflates the request, the "
            "upload time and the prompt's token count without adding detail the "
            "model can use.",
        )
        self._vision_max_edge = self._bind_spin(
            "vision_max_edge", 256, 8192, step=128, suffix=" px"
        )
        self._row(
            vision,
            "Longest edge",
            self._vision_max_edge,
            "The frame is scaled down so neither side exceeds this. Raise it only "
            "if the model is missing small objects.",
        )
        self._vision_quality = self._bind_spin(
            "vision_jpeg_quality", 10, 100, step=5, suffix=" %"
        )
        self._row(
            vision,
            "JPEG quality",
            self._vision_quality,
            "Lower means a smaller request and visible compression artefacts. "
            "85% is a good balance for photographic images.",
        )

        body.addStretch(1)
        return page

    def _build_ai_page(self) -> QWidget:
        page, body = self._new_page(
            "AI", "How model output is handled and how much of it is kept."
        )

        guidance = self._card(body, "Suggestions are never applied for you")
        self._paragraph(
            guidance,
            "Model output always arrives as a suggestion in the review panel. "
            "Nothing is written into an annotation until you accept it, field by "
            "field or all at once, and every accepted value is stamped with the "
            "model that produced it.",
        )
        self._paragraph(
            guidance,
            "There is deliberately no auto-apply switch. A dataset whose labels "
            "were never looked at is worth less than no dataset at all, and the "
            "provenance trail is what lets you tell the two apart later.",
            muted=True,
        )

        history = self._card(body, "History retention")
        self._paragraph(
            history,
            "Every request and response is recorded in the project so you can "
            "reopen a suggestion, compare it with what you kept, and see which "
            "model produced it.",
            muted=True,
        )
        self._history_count = KeyValueRow("Stored entries", "0", key_width=120)
        history.addWidget(self._history_count)
        self._history_limit = self._bind_spin(
            "ai_history_limit", 1, MAX_AI_HISTORY_ENTRIES, step=10, suffix=" entries"
        )
        self._row(
            history,
            "Keep at most",
            self._history_limit,
            "Applied when you press OK: entries beyond this count are dropped, "
            "oldest first. The project file shrinks accordingly.",
        )

        clear_row = QHBoxLayout()
        clear_row.addStretch(1)
        self._clear_history_button = QPushButton("Clear AI history", self)
        self._clear_history_button.setProperty("variant", "danger")
        self._clear_history_button.clicked.connect(self._on_clear_ai_history)
        clear_row.addWidget(self._clear_history_button)
        history.addLayout(clear_row)

        self._refresh_history_count()
        body.addStretch(1)
        return page

    def _build_keyboard_page(self) -> QWidget:
        page, body = self._new_page(
            "Keyboard",
            "Click a field and press the combination you want. Clear a field to "
            "leave the action unbound.",
        )

        self._conflict_banner = QLabel("", self)
        self._conflict_banner.setProperty("role", "error")
        self._conflict_banner.setWordWrap(True)
        self._conflict_banner.setVisible(False)
        body.addWidget(self._conflict_banner)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        reset_all = QPushButton("Reset all shortcuts", self)
        reset_all.setProperty("variant", "danger")
        reset_all.setToolTip("Restore every binding to its factory default.")
        reset_all.clicked.connect(self._on_reset_all_shortcuts)
        actions.addWidget(reset_all)
        actions.addStretch(1)
        body.addLayout(actions)

        self._shortcut_host = QWidget(page)
        self._shortcut_layout = QVBoxLayout(self._shortcut_host)
        self._shortcut_layout.setContentsMargins(0, 0, 0, 0)
        self._shortcut_layout.setSpacing(12)
        body.addWidget(self._shortcut_host)

        body.addStretch(1)
        return page

    def _build_autosave_page(self) -> QWidget:
        page, body = self._new_page(
            "Autosave", "A safety net for the work between two explicit saves."
        )

        card = self._card(body, "Autosave")
        self._autosave_enabled = self._bind_check(
            "autosave_enabled", "Autosave while I work"
        )
        self._check_row(card, self._autosave_enabled)
        self._autosave_interval = self._bind_spin(
            "autosave_interval_seconds",
            MIN_AUTOSAVE_INTERVAL_SECONDS,
            MAX_AUTOSAVE_INTERVAL_SECONDS,
            step=5,
            suffix=" s",
        )
        self._row(
            card,
            "Save every",
            self._autosave_interval,
            f"Between {MIN_AUTOSAVE_INTERVAL_SECONDS} seconds and "
            f"{MAX_AUTOSAVE_INTERVAL_SECONDS // 60} minutes. The timer only runs "
            "when there is something unsaved.",
        )

        explain = self._card(body, "What autosave writes")
        self._paragraph(
            explain,
            "Autosave writes a separate recovery file next to your project. It "
            "never touches your project file, and it never touches the JSON "
            "files you imported alongside your images - those are only rewritten "
            "when you explicitly export or, if you have allowed it for this "
            "project, save back over the source.",
        )
        self._paragraph(
            explain,
            "If the application stops unexpectedly, the recovery file is offered "
            "the next time you open the project.",
            muted=True,
        )

        body.addStretch(1)
        return page

    def _build_advanced_page(self) -> QWidget:
        page, body = self._new_page(
            "Advanced", "Diagnostics, disk usage, and the big reset."
        )

        diagnostics = self._card(body, "Diagnostics")
        self._log_level = self._bind_combo(
            "log_level", [(level.capitalize(), level) for level in LOG_LEVELS]
        )
        self._row(
            diagnostics,
            "Log level",
            self._log_level,
            "Debug records every request and cache decision and grows the log "
            "quickly. Credentials and image payloads are stripped at every level.",
        )
        self._log_path_row = KeyValueRow(
            "Log file", str(log_file_path()), key_width=120
        )
        diagnostics.addWidget(self._log_path_row)
        log_actions = QHBoxLayout()
        log_actions.addStretch(1)
        open_logs = QPushButton("Open log folder", self)
        open_logs.setIcon(icon("folder", size=16, color=self._tokens.text_secondary))
        open_logs.clicked.connect(self._on_open_log_folder)
        self._register_icon(
            lambda b=open_logs: b.setIcon(
                icon("folder", size=16, color=self._tokens.text_secondary)
            )
        )
        log_actions.addWidget(open_logs)
        diagnostics.addLayout(log_actions)

        caches = self._card(body, "Caches")
        self._cache_row = KeyValueRow("On disk", "Measuring...", key_width=120)
        caches.addWidget(self._cache_row)
        self._paragraph(
            caches,
            f"Cache folder: {cache_dir()}",
            muted=True,
        )
        cache_actions = QHBoxLayout()
        cache_actions.addStretch(1)
        self._clear_cache_button = QPushButton("Clear caches", self)
        self._clear_cache_button.setToolTip(
            "Deletes the cache folder's contents and drops the in-memory image "
            "caches. Nothing in your project is affected; thumbnails are simply "
            "regenerated on demand."
        )
        self._clear_cache_button.clicked.connect(self._on_clear_caches)
        cache_actions.addWidget(self._clear_cache_button)
        caches.addLayout(cache_actions)

        danger = self._card(body, "Reset")
        self._paragraph(
            danger,
            "Restores every preference on every page - including keyboard "
            "shortcuts, window layout, recent projects and stored API keys - to "
            "the state of a fresh installation. Your projects, images and "
            "annotations are not touched.",
        )
        reset_actions = QHBoxLayout()
        reset_actions.addStretch(1)
        reset_button = QPushButton("Reset all settings...", self)
        reset_button.setProperty("variant", "danger")
        reset_button.clicked.connect(self._on_reset_all_settings)
        reset_actions.addWidget(reset_button)
        danger.addLayout(reset_actions)

        body.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Appearance helpers
    # ------------------------------------------------------------------

    def _reload_theme_combo(self) -> None:
        mode = ThemeMode(read_preference(self._settings, "theme_mode"))
        index = self._theme_combo.findData(mode)
        with QSignalBlocker(self._theme_combo):
            self._theme_combo.setCurrentIndex(max(0, index))

    def _reload_scale_slider(self) -> None:
        percent = int(round(float(read_preference(self._settings, "ui_scale")) * 100))
        with QSignalBlocker(self._scale_slider):
            self._scale_slider.setValue(
                max(self._SCALE_MIN_PERCENT, min(self._SCALE_MAX_PERCENT, percent))
            )
        self._scale_value.setText(f"{self._scale_slider.value()}%")

    def _on_theme_selected(self, _index: int) -> None:
        """Stage the theme and preview it at once."""
        try:
            mode = self._theme_combo.currentData()
            if not isinstance(mode, ThemeMode):
                return
            self._stage("theme_mode", mode)
            self.themeChangeRequested.emit(mode)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Theme preview failed: %s", exc)
            self._show_status("Could not switch the theme; see the log.", error=True)

    def _on_scale_slider(self, value: int) -> None:
        """Stage the scale; the preview itself is throttled.

        Rebuilding the global stylesheet is not free, and a slider drag emits a
        value for every pixel of travel.
        """
        try:
            self._scale_value.setText(f"{value}%")
            self._stage("ui_scale", round(value / 100.0, 3))
            self._scale_timer.start()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scale preview failed: %s", exc)

    def _emit_scale_preview(self) -> None:
        try:
            self.uiScaleChangeRequested.emit(round(self._scale_slider.value() / 100.0, 3))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scale preview failed: %s", exc)

    # ------------------------------------------------------------------
    # Shortcuts
    # ------------------------------------------------------------------

    def _load_shortcuts(self) -> None:
        """Build the shortcut table from the persisted bindings."""
        try:
            self._staged_shortcuts = dict(self._settings.all_shortcuts())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read shortcuts: %s", exc)
            self._staged_shortcuts = dict(DEFAULT_SHORTCUTS)
        self._rebuild_shortcut_rows()
        self._update_conflicts()

    def _rebuild_shortcut_rows(self) -> None:
        while self._shortcut_layout.count():
            item = self._shortcut_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self._shortcut_editors.clear()
        self._shortcut_markers.clear()
        self._shortcut_reset_buttons.clear()

        grouped: list[tuple[str, list[str]]] = [
            (group, [aid for aid in ids if aid in self._staged_shortcuts])
            for group, ids in SHORTCUT_GROUPS.items()
        ]
        known = {aid for _group, ids in SHORTCUT_GROUPS.items() for aid in ids}
        # Bindings left behind by a renamed action stay visible so the user can
        # find and clear them instead of wondering what stole their key.
        orphans = sorted(aid for aid in self._staged_shortcuts if aid not in known)
        if orphans:
            grouped.append(("Other", orphans))

        for group, action_ids in grouped:
            if not action_ids:
                continue
            card = Card(margins=(16, 8, 16, 16), spacing=6)
            card.add(SectionHeader(group, card))
            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(0, 1)
            for row, action_id in enumerate(action_ids):
                self._build_shortcut_row(grid, row, action_id)
            card.add_layout(grid)
            self._shortcut_layout.addWidget(card)

    def _build_shortcut_row(self, grid: QGridLayout, row: int, action_id: str) -> None:
        label = QLabel(_action_label(action_id))
        label.setWordWrap(True)
        grid.addWidget(label, row, 0)

        editor = KeySequenceEdit(self._staged_shortcuts.get(action_id, ""))
        editor.setFixedWidth(190)
        editor.sequenceEdited.connect(
            lambda text, aid=action_id: self._on_shortcut_edited(aid, text)
        )
        grid.addWidget(editor, row, 1)
        self._shortcut_editors[action_id] = editor

        marker = QLabel("")
        marker.setProperty("role", "error")
        marker.setFixedWidth(18)
        marker.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(marker, row, 2)
        self._shortcut_markers[action_id] = marker

        default = DEFAULT_SHORTCUTS.get(action_id, "")
        reset = IconButton("undo", "", size=15)
        reset.setToolTip(
            f"Reset to the default ({default})"
            if default
            else "This action has no default binding; reset clears it."
        )
        reset.clicked.connect(lambda *_: self._reset_shortcut(action_id))
        reset.refresh_icon(self._tokens.text_secondary)
        self._shortcut_reset_buttons[action_id] = reset
        grid.addWidget(reset, row, 3)

    def _on_shortcut_edited(self, action_id: str, sequence: str) -> None:
        try:
            current = self._staged_shortcuts.get(action_id, "")
            # Compared canonically: ``editingFinished`` fires on plain focus-out
            # and reports Qt's spelling, so a raw comparison would treat merely
            # tabbing past the Delete field as an edit.
            if canonical_sequence(current) == canonical_sequence(sequence):
                return
            self._staged_shortcuts[action_id] = sequence
            self._update_conflicts()
            self._update_button_state()
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Could not stage shortcut %s: %s", action_id, exc)

    def _reset_shortcut(self, action_id: str) -> None:
        try:
            default = DEFAULT_SHORTCUTS.get(action_id, "")
            self._staged_shortcuts[action_id] = default
            editor = self._shortcut_editors.get(action_id)
            if editor is not None:
                editor.set_sequence_text(default)
            self._update_conflicts()
            self._update_button_state()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not reset shortcut %s: %s", action_id, exc)

    def _on_reset_all_shortcuts(self) -> None:
        try:
            changed = sum(
                1
                for aid, seq in self._staged_shortcuts.items()
                if seq != DEFAULT_SHORTCUTS.get(aid, "")
            )
            if changed and not self._confirm(
                "Reset all shortcuts?",
                f"{changed} customised binding(s) will be replaced by the "
                "factory defaults. Bindings for actions that no longer exist "
                "will be removed.",
                "Reset shortcuts",
            ):
                return
            self._staged_shortcuts = dict(DEFAULT_SHORTCUTS)
            self._rebuild_shortcut_rows()
            self._update_conflicts()
            self._update_button_state()
            self._show_status("Shortcuts reset - press OK or Apply to keep them.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not reset shortcuts: %s", exc)
            self._show_status("Could not reset the shortcuts; see the log.", error=True)

    def _update_conflicts(self) -> None:
        """Repaint conflict markers from the staged bindings."""
        conflicts = shortcut_conflicts(self._staged_shortcuts)
        conflicted: dict[str, str] = {}
        for sequence, action_ids in conflicts.items():
            names = ", ".join(_action_label(aid) for aid in action_ids)
            for action_id in action_ids:
                conflicted[action_id] = f"{sequence} is also bound to: {names}"

        for action_id, editor in self._shortcut_editors.items():
            reason = conflicted.get(action_id, "")
            editor.set_conflicted(bool(reason), reason)
            marker = self._shortcut_markers.get(action_id)
            if marker is not None:
                marker.setText("!" if reason else "")
                marker.setToolTip(reason)

        if conflicts:
            summary = "; ".join(
                f"{sequence} -> {', '.join(_action_label(a) for a in actions)}"
                for sequence, actions in sorted(conflicts.items())
            )
            self._conflict_banner.setText(
                f"{len(conflicts)} duplicate binding(s). Qt lets one winner take "
                f"the key and silently ignores the rest: {summary}"
            )
            self._conflict_banner.setVisible(True)
        else:
            self._conflict_banner.clear()
            self._conflict_banner.setVisible(False)

    def _shortcuts_dirty(self) -> bool:
        try:
            stored = self._settings.all_shortcuts()
        except Exception:  # noqa: BLE001
            return True
        if set(stored) != set(self._staged_shortcuts):
            return True
        return any(
            canonical_sequence(sequence) != canonical_sequence(stored.get(action_id, ""))
            for action_id, sequence in self._staged_shortcuts.items()
        )

    # ------------------------------------------------------------------
    # AI history
    # ------------------------------------------------------------------

    def _refresh_history_count(self) -> None:
        count = self._history_length()
        self._history_count.set_value(str(count))
        self._clear_history_button.setEnabled(count > 0)
        if count == 0:
            self._clear_history_button.setToolTip(
                "There is no AI history in this project yet."
            )
        else:
            self._clear_history_button.setToolTip(
                f"Permanently deletes all {count} recorded request/response "
                "entries from this project."
            )

    def _history_length(self) -> int:
        try:
            return len(self._service.project.ai_history)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not read AI history: %s", exc)
            return 0

    def _on_clear_ai_history(self) -> None:
        try:
            count = self._history_length()
            if count <= 0:
                return
            if not self._confirm(
                "Clear AI history?",
                f"All {count} recorded model request/response entries in this "
                "project will be permanently deleted. Annotations, provenance "
                "stamps and the images themselves are not affected. This cannot "
                "be undone.",
                "Clear history",
            ):
                return
            self._service.project.clear_ai_history()
            self._refresh_history_count()
            self.aiHistoryCleared.emit()
            self._service.emit_status("AI history cleared", Severity.INFO)
            self._show_status("AI history cleared.")
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.exception("Could not clear the AI history")
            self._show_status(f"Could not clear the AI history: {exc}", error=True)

    def _trim_history(self) -> None:
        """Apply the retention limit to the project's recorded history."""
        try:
            limit = int(self._staged.get("ai_history_limit", self._history_limit.value()))
            history = self._service.project.ai_history
            if limit >= len(history):
                return
            self._service.project.ai_history = list(history[:limit])
            self._service.project.touch()
            self._refresh_history_count()
            self.aiHistoryCleared.emit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not apply the AI history limit: %s", exc)

    # ------------------------------------------------------------------
    # Advanced actions
    # ------------------------------------------------------------------

    def _on_open_log_folder(self) -> None:
        try:
            folder = log_file_path().parent
            ensure_dir(folder)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self._show_status(f"Could not open {folder}", error=True)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.warning("Could not open the log folder: %s", exc)
            self._show_status(f"Could not open the log folder: {exc}", error=True)

    def _refresh_cache_size(self) -> None:
        """Measure the on-disk cache without touching the GUI thread."""
        try:
            folder = cache_dir()
            if not folder.exists():
                self._on_cache_measured(0, 0)
                return
            self._cache_row.set_value("Measuring...")
            self._probe_relay.cancelled = False
            self._probe_pool.start(_CacheProbeTask(folder, self._probe_relay))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not start the cache probe: %s", exc)
            self._cache_row.set_value("Unavailable")

    def _on_cache_measured(self, total_bytes: int, files: int) -> None:
        try:
            if files <= 0:
                self._cache_row.set_value("Empty")
            else:
                self._cache_row.set_value(f"{human_size(total_bytes)} in {files} file(s)")
        except RuntimeError:  # pragma: no cover - dialog closed mid-probe
            pass

    def _on_clear_caches(self) -> None:
        try:
            folder = cache_dir()
            removed = 0
            if folder.exists():
                for entry in folder.iterdir():
                    try:
                        if entry.is_dir():
                            _remove_tree(entry)
                        else:
                            entry.unlink()
                        removed += 1
                    except OSError as exc:
                        logger.debug("Could not remove cache entry %s: %s", entry, exc)
            self.clearCachesRequested.emit()
            self._refresh_cache_size()
            self._show_status(
                f"Cleared {removed} cache entr{'y' if removed == 1 else 'ies'}."
                if removed
                else "Caches dropped."
            )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.exception("Could not clear the caches")
            self._show_status(f"Could not clear the caches: {exc}", error=True)

    def _on_reset_all_settings(self) -> None:
        try:
            if not self._confirm(
                "Reset all settings?",
                "Every preference on every page returns to its factory default. "
                "That includes your keyboard shortcuts, the window layout and "
                "panel sizes, the recent-projects list, remembered folders and "
                "any stored API keys - those will have to be entered again. "
                "Projects, images and annotations are not touched. This cannot "
                "be undone.",
                "Reset everything",
            ):
                return
            self._settings.clear_all()
            self._staged.clear()
            for reload in self._reloaders:
                try:
                    reload()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Could not reload an editor after reset: %s", exc)
            self._load_shortcuts()
            self._sync_dependencies()
            self._refresh_history_count()
            self._update_button_state()

            # The live-preview pair must follow the store back to its defaults.
            self.themeChangeRequested.emit(
                ThemeMode(read_preference(self._settings, "theme_mode"))
            )
            self.uiScaleChangeRequested.emit(
                float(read_preference(self._settings, "ui_scale"))
            )
            self.settingsChanged.emit()
            self.shortcutsChanged.emit()
            self._show_status("All settings restored to their defaults.")
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.exception("Could not reset the settings")
            self._show_status(f"Could not reset the settings: {exc}", error=True)

    # ------------------------------------------------------------------
    # Commit / cancel
    # ------------------------------------------------------------------

    def _sync_dependencies(self) -> None:
        """Grey out controls whose master switch is off."""
        try:
            self._toast_duration.setEnabled(self._show_toasts.isChecked())
            self._toast_duration.setToolTip(
                ""
                if self._show_toasts.isChecked()
                else "Enable toast notifications to change how long they stay."
            )
            self._autosave_interval.setEnabled(self._autosave_enabled.isChecked())
            self._autosave_interval.setToolTip(
                ""
                if self._autosave_enabled.isChecked()
                else "Enable autosave to change the interval."
            )
        except (AttributeError, RuntimeError):
            # Called once during construction before every page exists.
            pass

    def _update_button_state(self) -> None:
        try:
            self._apply_button.setEnabled(self.has_pending_changes())
        except (AttributeError, RuntimeError):
            pass

    def _commit(self) -> bool:
        """Write staged values to the store. Returns True on success."""
        try:
            shortcut_changes = self._shortcuts_dirty()
            self._trim_history()

            known = {
                name: value
                for name, value in self._staged.items()
                if _property_of(self._settings, name) is not None
            }
            if known:
                self._settings.update(known)
            for name, value in self._staged.items():
                if name not in known:
                    write_preference(self._settings, name, value)

            if shortcut_changes:
                # "Reset all shortcuts" drops ids that no longer exist from the
                # staged map, so their stored overrides have to be removed
                # explicitly - writing only what is staged would leave them
                # behind for ever, still stealing their key and keeping the
                # dialog permanently dirty.
                for action_id in list(self._settings.all_shortcuts()):
                    if action_id not in self._staged_shortcuts:
                        self._settings.reset_shortcuts(action_id)
                for action_id, sequence in self._staged_shortcuts.items():
                    self._settings.set_shortcut(action_id, sequence)

            if "log_level" in self._staged:
                configure_logging(level=str(self._staged["log_level"]), console=True)

            self._settings.sync()
            self._staged.clear()
            self._initial_theme = ThemeMode(
                read_preference(self._settings, "theme_mode")
            )
            self._initial_scale = float(read_preference(self._settings, "ui_scale"))
            self._update_button_state()

            self.settingsChanged.emit()
            if shortcut_changes:
                self.shortcutsChanged.emit()
            return True
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.exception("Could not save the preferences")
            self._show_status(f"Could not save the preferences: {exc}", error=True)
            QMessageBox.warning(
                self,
                "Preferences not saved",
                f"The preferences could not be written:\n\n{exc}\n\n"
                "The log has the details.",
            )
            return False

    def _on_apply(self) -> None:
        if self._commit():
            self._show_status("Preferences saved.")

    def _on_ok(self) -> None:
        if self._commit():
            self.accept()

    def reject(self) -> None:  # noqa: D102 - QDialog override
        """Cancel: roll back the two settings that previewed live."""
        try:
            self._scale_timer.stop()
            # The store was never written, so the rollback is purely a matter of
            # telling the application to re-apply what it had before.
            self.themeChangeRequested.emit(self._initial_theme)
            self.uiScaleChangeRequested.emit(self._initial_scale)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not restore the previewed theme: %s", exc)
        super().reject()

    def done(self, result: int) -> None:  # noqa: D102 - QDialog override
        """Stop the cache probe before Qt tears the dialog down.

        The pool is parented to the dialog, so its destructor joins the worker
        with no timeout. Cancelling first is what keeps that join instant: a
        walk over a cold or networked cache folder must not stall the window on
        its way closed.
        """
        try:
            self._scale_timer.stop()
            self._probe_relay.cancelled = True
            self._probe_pool.clear()
            self._probe_pool.waitForDone(3000)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Cache probe shutdown: %s", exc)
        super().done(result)

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _confirm(self, title: str, body: str, accept_text: str) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(title)
        box.setInformativeText(body)
        confirm = box.addButton(accept_text, QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is confirm

    def _show_status(self, message: str, *, error: bool = False) -> None:
        """Say what just happened in the footer, then let it fade."""
        set_property(self._status, "role", "error" if error else "muted")
        self._status.setText(message)
        if message:
            QTimer.singleShot(6000, lambda: self._clear_status(message))

    def _clear_status(self, expected: str) -> None:
        try:
            if self._status.text() == expected:
                self._status.clear()
        except RuntimeError:  # pragma: no cover - dialog already destroyed
            pass


def _remove_tree(folder: Path) -> None:
    """Delete a directory tree without importing shutil for one call."""
    for root, dirs, names in os.walk(folder, topdown=False):
        for name in names:
            try:
                os.unlink(os.path.join(root, name))
            except OSError:
                pass
        for name in dirs:
            try:
                os.rmdir(os.path.join(root, name))
            except OSError:
                pass
    try:
        os.rmdir(folder)
    except OSError:
        pass
