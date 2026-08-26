"""Application-level preferences backed by :class:`QSettings`.

Scope rule: everything in here belongs to *the installation*, not to a
document. Anything that must travel with a shared ``.lfproj`` (schema, model
presets, export options, the autosave interval that project was edited with)
lives on :class:`app.models.project.Project` instead. The two overlap
deliberately for autosave and batch concurrency: the values here are the
defaults a *new* project inherits.

Everything is read defensively. ``QSettings`` on Windows stores values in the
registry as strings, an INI backend stores them as text, and a hand-edited or
half-written value must never crash startup - so every accessor coerces and
falls back to the documented default instead of raising.
"""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

from PyQt6.QtCore import QSettings

from app.constants import (
    LEGACY_APP_SHORT_NAME,
    LEGACY_ORG_NAME,
    APP_SHORT_NAME,
    DEFAULT_AUTOSAVE_INTERVAL_SECONDS,
    DEFAULT_BATCH_CONCURRENCY,
    MAX_AUTOSAVE_INTERVAL_SECONDS,
    MAX_BATCH_CONCURRENCY,
    MAX_RECENT_PROJECTS,
    MIN_AUTOSAVE_INTERVAL_SECONDS,
    ORG_NAME,
    THUMBNAIL_CACHE_LIMIT,
    THUMBNAIL_SIZE,
    ThemeMode,
)
from app.utils.logging import get_logger
from app.utils.paths import is_within, normalise_key

logger = get_logger(__name__)

__all__ = [
    "Settings",
    "DEFAULT_SHORTCUTS",
    "SHORTCUT_LABELS",
    "SHORTCUT_GROUPS",
    "LOG_LEVELS",
]

# ---------------------------------------------------------------------------
# Keyboard shortcuts
# ---------------------------------------------------------------------------

#: Action id -> default key sequence (portable ``QKeySequence`` text).
#:
#: Bare ``1``/``2``/``3`` are reserved for the review verdicts because those
#: are the highest-frequency keystrokes in a review session; zoom-to-100%
#: therefore takes ``Ctrl+1`` rather than the more conventional bare ``1``.
DEFAULT_SHORTCUTS: Final[dict[str, str]] = {
    # File
    "new_project": "Ctrl+N",
    "open_project": "Ctrl+O",
    "save": "Ctrl+S",
    "save_as": "Ctrl+Shift+S",
    "close_project": "Ctrl+W",
    "import": "Ctrl+I",
    "export": "Ctrl+E",
    "settings": "Ctrl+,",
    "quit": "Ctrl+Q",
    # Edit
    "undo": "Ctrl+Z",
    "redo": "Ctrl+Shift+Z",
    "copy": "Ctrl+C",
    "paste": "Ctrl+V",
    "duplicate": "Ctrl+D",
    "delete_box": "Delete",
    "select_all": "Ctrl+A",
    "deselect": "Esc",
    "search": "Ctrl+F",
    # Navigation
    "next_image": "Right",
    "prev_image": "Left",
    "next_image_alt": "D",
    "prev_image_alt": "A",
    "first_image": "Home",
    "last_image": "End",
    "next_object": "Tab",
    "prev_object": "Shift+Tab",
    # Canvas
    "select_tool": "V",
    "create_box": "B",
    "pan_tool": "H",
    "fit_image": "F",
    "zoom_100": "Ctrl+1",
    "zoom_in": "Ctrl++",
    "zoom_out": "Ctrl+-",
    "toggle_grid": "Ctrl+G",
    "toggle_labels": "Ctrl+L",
    # Review
    "approve": "1",
    "needs_review": "2",
    "reject": "3",
    # AI
    "ai_analyze": "Ctrl+R",
    "batch_analyze": "Ctrl+Shift+R",
    "model_manager": "Ctrl+M",
    "prompt_manager": "Ctrl+P",
    # Tools
    "validate": "Ctrl+Shift+V",
    "schema_manager": "Ctrl+Shift+M",
    "augmentation": "Ctrl+Shift+G",
    "statistics": "Ctrl+Shift+I",
    "toggle_theme": "Ctrl+Shift+T",
}

#: Human-readable names for the shortcut editor.
SHORTCUT_LABELS: Final[dict[str, str]] = {
    "new_project": "New project",
    "open_project": "Open project",
    "save": "Save project",
    "save_as": "Save project as",
    "close_project": "Close project",
    "import": "Import images or dataset",
    "export": "Export dataset",
    "settings": "Preferences",
    "quit": "Quit",
    "undo": "Undo",
    "redo": "Redo",
    "copy": "Copy annotations",
    "paste": "Paste annotations",
    "duplicate": "Duplicate annotation",
    "delete_box": "Delete annotation",
    "select_all": "Select all annotations",
    "deselect": "Clear selection",
    "search": "Focus search box",
    "next_image": "Next image",
    "prev_image": "Previous image",
    "next_image_alt": "Next image (alternate)",
    "prev_image_alt": "Previous image (alternate)",
    "first_image": "First image",
    "last_image": "Last image",
    "next_object": "Next annotation",
    "prev_object": "Previous annotation",
    "select_tool": "Select tool",
    "create_box": "Draw box tool",
    "pan_tool": "Pan tool",
    "fit_image": "Fit image to view",
    "zoom_100": "Zoom to 100%",
    "zoom_in": "Zoom in",
    "zoom_out": "Zoom out",
    "toggle_grid": "Show/hide canvas grid",
    "toggle_labels": "Show/hide box labels",
    "approve": "Mark approved",
    "needs_review": "Mark needs review",
    "reject": "Mark rejected",
    "ai_analyze": "Analyze current image",
    "batch_analyze": "Batch analyze",
    "model_manager": "Model manager",
    "prompt_manager": "Prompt manager",
    "validate": "Validate dataset",
    "schema_manager": "Schema manager",
    "statistics": "Statistics",
    "toggle_theme": "Toggle dark/light theme",
}

#: Display grouping for the shortcut editor, in presentation order.
SHORTCUT_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "File": (
        "new_project",
        "open_project",
        "save",
        "save_as",
        "close_project",
        "import",
        "export",
        "settings",
        "quit",
    ),
    "Edit": (
        "undo",
        "redo",
        "copy",
        "paste",
        "duplicate",
        "delete_box",
        "select_all",
        "deselect",
        "search",
    ),
    "Navigate": (
        "next_image",
        "prev_image",
        "next_image_alt",
        "prev_image_alt",
        "first_image",
        "last_image",
        "next_object",
        "prev_object",
    ),
    "Canvas": (
        "select_tool",
        "create_box",
        "pan_tool",
        "fit_image",
        "zoom_100",
        "zoom_in",
        "zoom_out",
        "toggle_grid",
        "toggle_labels",
    ),
    "Review": ("approve", "needs_review", "reject"),
    "AI": ("ai_analyze", "batch_analyze", "model_manager", "prompt_manager"),
    "Tools": ("validate", "schema_manager", "statistics", "toggle_theme"),
}

#: Accepted values for :attr:`Settings.log_level`.
LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


# ---------------------------------------------------------------------------
# Storage keys
# ---------------------------------------------------------------------------

_K_THEME_MODE = "ui/theme_mode"
_K_UI_SCALE = "ui/scale"
_K_SHOW_TOASTS = "ui/show_toasts"
_K_TOAST_DURATION = "ui/toast_duration_ms"
_K_THUMBNAIL_SIZE = "ui/thumbnail_size"
_K_THUMBNAIL_CACHE = "ui/thumbnail_cache_limit"
_K_MINIMAP = "ui/minimap_enabled"
_K_CROP_VIEWER = "ui/crop_viewer_enabled"
_K_CANVAS_GRID = "canvas/show_grid"
_K_CANVAS_LABELS = "canvas/show_labels"

_K_AUTOSAVE_ENABLED = "editing/autosave_enabled"
_K_AUTOSAVE_INTERVAL = "editing/autosave_interval_seconds"
_K_CONFIRM_DELETE = "editing/confirm_annotation_delete"
_K_VALIDATE_BEFORE_EXPORT = "editing/validate_before_export"

_K_LOG_LEVEL = "diagnostics/log_level"

_K_LAST_IMPORT_DIR = "paths/last_import_dir"
_K_LAST_EXPORT_DIR = "paths/last_export_dir"
_K_LAST_PROJECT_DIR = "paths/last_project_dir"
_K_RESTORE_LAST_PROJECT = "paths/restore_last_project"
_K_RECENT_PROJECTS = "recent/projects"

_K_BATCH_CONCURRENCY = "ai/batch_concurrency"
_K_VISION_MAX_EDGE = "ai/vision_max_edge"
_K_VISION_JPEG_QUALITY = "ai/vision_jpeg_quality"

_K_WINDOW_GEOMETRY = "window/geometry"
_K_WINDOW_STATE = "window/state"
_SPLITTER_PREFIX = "window/splitter/"
_SHORTCUT_PREFIX = "shortcuts/"
_CREDENTIAL_PREFIX = "credentials/"

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "t", "y"})
#: An empty value is deliberately absent here: a half-written or hand-cleared
#: entry means "no value", so it must fall back to the documented default the
#: same way :meth:`Settings._get_str` and :meth:`Settings._get_path` do.
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", "f", "n"})


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------


def _to_bytes(value: Any) -> bytes:
    """Accept ``bytes``/``bytearray``/``memoryview``/``QByteArray`` uniformly."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    data = getattr(value, "data", None)
    if callable(data):  # QByteArray
        return bytes(data())
    return bytes(value)


def _canonical_sequence(sequence: str) -> str:
    """Comparison key for a key sequence.

    Case and whitespace around ``+`` are irrelevant to Qt, so ``Ctrl+Shift+Z``
    and ``ctrl + shift + z`` must be reported as the same binding when the
    settings UI looks for conflicts.
    """
    return "+".join(part.strip() for part in str(sequence).split("+")).casefold()


def _is_transient(path: Path) -> bool:
    """True when ``path`` lives under the operating system's temp directory."""
    try:
        return is_within(path, Path(tempfile.gettempdir()))
    except (OSError, ValueError):
        return False


class Settings:
    """Typed facade over ``QSettings(ORG_NAME, APP_SHORT_NAME)``.

    A single instance is normally shared through :meth:`instance`; tests may
    construct their own with an injected backend (for example a
    ``QSettings.Format.IniFormat`` file in a temporary directory) so they never
    touch the developer's real registry hive.
    """

    _instance: Settings | None = None

    def __init__(self, backend: QSettings | None = None) -> None:
        self._settings: QSettings = backend or QSettings(ORG_NAME, APP_SHORT_NAME)
        if backend is None:
            self._migrate_from_legacy_identity()

    # -- rename migration ---------------------------------------------------

    def _migrate_from_legacy_identity(self) -> None:
        """Carry settings over from the name this app shipped under before.

        QSettings is keyed by (organisation, application), so renaming the
        application would otherwise silently orphan every preference, custom
        shortcut, the recent-project list and -- most importantly -- the stored
        API keys. Copied once, only into an empty store, and the old keys are
        left untouched so a downgrade still works.
        """
        try:
            if self._settings.allKeys():
                return  # already has data; nothing to migrate into
            legacy = QSettings(LEGACY_ORG_NAME, LEGACY_APP_SHORT_NAME)
            keys = legacy.allKeys()
            if not keys:
                return
            for key in keys:
                self._settings.setValue(key, legacy.value(key))
            self._settings.sync()
            logger.info(
                "migrated %d setting(s) from the previous application name", len(keys)
            )
        except Exception as exc:  # noqa: BLE001 - never block startup over this
            logger.warning("could not migrate previous settings: %s", exc)

    # -- singleton ----------------------------------------------------------

    @classmethod
    def instance(cls) -> Settings:
        """Process-wide settings object."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def set_instance(cls, settings: Settings | None) -> None:
        """Replace the shared instance (used by tests and the app bootstrap)."""
        cls._instance = settings

    @property
    def backend(self) -> QSettings:
        """The underlying store, for code that needs an escape hatch."""
        return self._settings

    @property
    def file_name(self) -> str:
        """Where the values live (registry path or ini file), for the about box."""
        return self._settings.fileName()

    def sync(self) -> None:
        """Flush pending writes; call before the process exits."""
        self._settings.sync()

    def clear_all(self) -> None:
        """Reset every stored preference, including shortcuts and credentials."""
        self._settings.clear()
        self._settings.sync()
        logger.info("All application settings cleared")

    # -- primitive accessors ------------------------------------------------

    def _raw(self, key: str) -> Any:
        try:
            return self._settings.value(key, None)
        except Exception as exc:  # noqa: BLE001 - a corrupt store must not kill startup
            logger.warning("Could not read setting %s: %s", key, exc)
            return None

    def _set(self, key: str, value: Any) -> None:
        try:
            self._settings.setValue(key, value)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not write setting %s: %s", key, exc)

    def _remove(self, key: str) -> None:
        try:
            self._settings.remove(key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not remove setting %s: %s", key, exc)

    def _get_bool(self, key: str, default: bool) -> bool:
        raw = self._raw(key)
        if raw is None:
            return default
        if isinstance(raw, bool):
            return raw
        token = str(raw).strip().casefold()
        if not token:
            return default
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
        logger.debug("Setting %s holds a non-boolean %r; using default", key, raw)
        return default

    def _get_int(
        self,
        key: str,
        default: int,
        *,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> int:
        raw = self._raw(key)
        value = default
        if raw is not None:
            try:
                # ``float`` first so a value written as "30.0" still reads back.
                value = int(float(str(raw).strip()))
            except (TypeError, ValueError):
                logger.debug("Setting %s holds a non-integer %r; using default", key, raw)
                value = default
        if minimum is not None:
            value = max(minimum, value)
        if maximum is not None:
            value = min(maximum, value)
        return value

    def _get_float(
        self,
        key: str,
        default: float,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> float:
        raw = self._raw(key)
        value = default
        if raw is not None:
            try:
                value = float(str(raw).strip())
            except (TypeError, ValueError):
                logger.debug("Setting %s holds a non-number %r; using default", key, raw)
                value = default
        if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
            value = default
        if minimum is not None:
            value = max(minimum, value)
        if maximum is not None:
            value = min(maximum, value)
        return value

    def _get_str(self, key: str, default: str) -> str:
        raw = self._raw(key)
        if raw is None:
            return default
        text = str(raw)
        return text if text else default

    def _get_path(self, key: str) -> Path | None:
        """Read a stored directory path.

        Existence is deliberately *not* checked: probing a disconnected network
        share here would stall the caller. Callers decide what to do with a
        path that has gone away.
        """
        raw = self._raw(key)
        if raw is None:
            return None
        text = str(raw).strip().strip('"')
        if not text:
            return None
        try:
            return Path(text)
        except (TypeError, ValueError, OSError):
            logger.debug("Setting %s holds an unusable path %r", key, raw)
            return None

    def _set_path(self, key: str, value: Path | str | None) -> None:
        if value is None:
            self._remove(key)
            return
        path = Path(value)
        try:
            if path.is_file():  # a file was passed where a folder is meant
                path = path.parent
        except OSError:
            pass
        self._set(key, str(path))

    def _get_json(self, key: str, default: Any) -> Any:
        raw = self._raw(key)
        if raw is None:
            return default
        if isinstance(raw, (list, tuple)):  # some backends round-trip lists natively
            return list(raw)
        try:
            return json.loads(str(raw))
        except (TypeError, ValueError):
            logger.debug("Setting %s is not valid JSON; using default", key)
            return default

    # -- appearance ---------------------------------------------------------

    @property
    def theme_mode(self) -> ThemeMode:
        raw = self._get_str(_K_THEME_MODE, ThemeMode.DARK.value)
        try:
            return ThemeMode(raw.strip().casefold())
        except ValueError:
            logger.debug("Unknown theme mode %r; falling back to dark", raw)
            return ThemeMode.DARK

    @theme_mode.setter
    def theme_mode(self, value: ThemeMode | str) -> None:
        mode = value if isinstance(value, ThemeMode) else ThemeMode(str(value).casefold())
        self._set(_K_THEME_MODE, mode.value)

    @property
    def ui_scale(self) -> float:
        """Font/metric multiplier, clamped so a bad value cannot orphan the UI."""
        return self._get_float(_K_UI_SCALE, 1.0, minimum=0.75, maximum=2.0)

    @ui_scale.setter
    def ui_scale(self, value: float) -> None:
        self._set(_K_UI_SCALE, round(max(0.75, min(2.0, float(value))), 3))

    @property
    def show_toasts(self) -> bool:
        return self._get_bool(_K_SHOW_TOASTS, True)

    @show_toasts.setter
    def show_toasts(self, value: bool) -> None:
        self._set(_K_SHOW_TOASTS, bool(value))

    @property
    def toast_duration_ms(self) -> int:
        return self._get_int(_K_TOAST_DURATION, 3500, minimum=500, maximum=30000)

    @toast_duration_ms.setter
    def toast_duration_ms(self, value: int) -> None:
        self._set(_K_TOAST_DURATION, max(500, min(30000, int(value))))

    @property
    def thumbnail_size(self) -> int:
        return self._get_int(_K_THUMBNAIL_SIZE, THUMBNAIL_SIZE, minimum=48, maximum=512)

    @thumbnail_size.setter
    def thumbnail_size(self, value: int) -> None:
        self._set(_K_THUMBNAIL_SIZE, max(48, min(512, int(value))))

    @property
    def thumbnail_cache_limit(self) -> int:
        """Maximum thumbnails kept in memory; ``0`` disables the cache."""
        return self._get_int(
            _K_THUMBNAIL_CACHE, THUMBNAIL_CACHE_LIMIT, minimum=0, maximum=100_000
        )

    @thumbnail_cache_limit.setter
    def thumbnail_cache_limit(self, value: int) -> None:
        self._set(_K_THUMBNAIL_CACHE, max(0, min(100_000, int(value))))

    @property
    def minimap_enabled(self) -> bool:
        return self._get_bool(_K_MINIMAP, True)

    @minimap_enabled.setter
    def minimap_enabled(self, value: bool) -> None:
        self._set(_K_MINIMAP, bool(value))

    @property
    def crop_viewer_enabled(self) -> bool:
        return self._get_bool(_K_CROP_VIEWER, True)

    @crop_viewer_enabled.setter
    def crop_viewer_enabled(self, value: bool) -> None:
        self._set(_K_CROP_VIEWER, bool(value))

    @property
    def canvas_show_grid(self) -> bool:
        return self._get_bool(_K_CANVAS_GRID, False)

    @canvas_show_grid.setter
    def canvas_show_grid(self, value: bool) -> None:
        self._set(_K_CANVAS_GRID, bool(value))

    @property
    def canvas_show_labels(self) -> bool:
        return self._get_bool(_K_CANVAS_LABELS, True)

    @canvas_show_labels.setter
    def canvas_show_labels(self, value: bool) -> None:
        self._set(_K_CANVAS_LABELS, bool(value))

    # -- editing ------------------------------------------------------------

    @property
    def autosave_enabled(self) -> bool:
        return self._get_bool(_K_AUTOSAVE_ENABLED, True)

    @autosave_enabled.setter
    def autosave_enabled(self, value: bool) -> None:
        self._set(_K_AUTOSAVE_ENABLED, bool(value))

    @property
    def autosave_interval_seconds(self) -> int:
        return self._get_int(
            _K_AUTOSAVE_INTERVAL,
            DEFAULT_AUTOSAVE_INTERVAL_SECONDS,
            minimum=MIN_AUTOSAVE_INTERVAL_SECONDS,
            maximum=MAX_AUTOSAVE_INTERVAL_SECONDS,
        )

    @autosave_interval_seconds.setter
    def autosave_interval_seconds(self, value: int) -> None:
        clamped = max(
            MIN_AUTOSAVE_INTERVAL_SECONDS,
            min(MAX_AUTOSAVE_INTERVAL_SECONDS, int(value)),
        )
        self._set(_K_AUTOSAVE_INTERVAL, clamped)

    @property
    def confirm_annotation_delete(self) -> bool:
        return self._get_bool(_K_CONFIRM_DELETE, True)

    @confirm_annotation_delete.setter
    def confirm_annotation_delete(self, value: bool) -> None:
        self._set(_K_CONFIRM_DELETE, bool(value))

    @property
    def validate_before_export(self) -> bool:
        return self._get_bool(_K_VALIDATE_BEFORE_EXPORT, True)

    @validate_before_export.setter
    def validate_before_export(self, value: bool) -> None:
        self._set(_K_VALIDATE_BEFORE_EXPORT, bool(value))

    # -- diagnostics --------------------------------------------------------

    @property
    def log_level(self) -> str:
        level = self._get_str(_K_LOG_LEVEL, "INFO").strip().upper()
        return level if level in LOG_LEVELS else "INFO"

    @log_level.setter
    def log_level(self, value: str) -> None:
        level = str(value).strip().upper()
        self._set(_K_LOG_LEVEL, level if level in LOG_LEVELS else "INFO")

    # -- AI -----------------------------------------------------------------

    @property
    def batch_concurrency(self) -> int:
        """Default number of parallel inference requests for new projects."""
        return self._get_int(
            _K_BATCH_CONCURRENCY,
            DEFAULT_BATCH_CONCURRENCY,
            minimum=1,
            maximum=MAX_BATCH_CONCURRENCY,
        )

    @batch_concurrency.setter
    def batch_concurrency(self, value: int) -> None:
        self._set(_K_BATCH_CONCURRENCY, max(1, min(MAX_BATCH_CONCURRENCY, int(value))))

    @property
    def vision_max_edge(self) -> int:
        """Longest edge (px) an image is downscaled to before it is sent to a model."""
        return self._get_int(_K_VISION_MAX_EDGE, 1536, minimum=256, maximum=8192)

    @vision_max_edge.setter
    def vision_max_edge(self, value: int) -> None:
        self._set(_K_VISION_MAX_EDGE, max(256, min(8192, int(value))))

    @property
    def vision_jpeg_quality(self) -> int:
        return self._get_int(_K_VISION_JPEG_QUALITY, 85, minimum=10, maximum=100)

    @vision_jpeg_quality.setter
    def vision_jpeg_quality(self, value: int) -> None:
        self._set(_K_VISION_JPEG_QUALITY, max(10, min(100, int(value))))

    # -- remembered locations ----------------------------------------------

    @property
    def last_import_dir(self) -> Path | None:
        return self._get_path(_K_LAST_IMPORT_DIR)

    @last_import_dir.setter
    def last_import_dir(self, value: Path | str | None) -> None:
        self._set_path(_K_LAST_IMPORT_DIR, value)

    @property
    def last_export_dir(self) -> Path | None:
        return self._get_path(_K_LAST_EXPORT_DIR)

    @last_export_dir.setter
    def last_export_dir(self, value: Path | str | None) -> None:
        self._set_path(_K_LAST_EXPORT_DIR, value)

    @property
    def last_project_dir(self) -> Path | None:
        return self._get_path(_K_LAST_PROJECT_DIR)

    @last_project_dir.setter
    def last_project_dir(self, value: Path | str | None) -> None:
        self._set_path(_K_LAST_PROJECT_DIR, value)

    @property
    def restore_last_project(self) -> bool:
        """Whether launching reopens the most recent project.

        Off by default: starting on a clean, empty project is predictable, and
        it means a project that has since moved or been deleted can never greet
        the user with an error dialog before they have done anything. Turn it
        on under Settings -> General.
        """
        return self._get_bool(_K_RESTORE_LAST_PROJECT, False)

    @restore_last_project.setter
    def restore_last_project(self, value: bool) -> None:
        self._set(_K_RESTORE_LAST_PROJECT, bool(value))

    # -- recent projects ----------------------------------------------------

    def recent_projects(self) -> list[Path]:
        """Most-recent-first list of project files.

        Entries are returned even when the file is currently unreachable: a
        project on a network share or an unplugged drive should still be
        offered (greyed out) rather than silently vanishing from the menu.
        Pruning of genuinely deleted files happens in :meth:`add_recent_project`.
        """
        stored = self._get_json(_K_RECENT_PROJECTS, [])
        if not isinstance(stored, list):
            return []
        paths: list[Path] = []
        seen: set[str] = set()
        for entry in stored:
            text = str(entry).strip()
            if not text:
                continue
            try:
                candidate = Path(text)
            except (TypeError, ValueError, OSError):
                continue
            if _is_transient(candidate):
                continue
            key = normalise_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            paths.append(candidate)
        return paths[:MAX_RECENT_PROJECTS]

    def add_recent_project(self, path: Path | str) -> list[Path]:
        """Move ``path`` to the front of the recent list and persist it.

        Deduplicates case-insensitively via :func:`normalise_key`, drops
        entries whose file has since been deleted, and caps the list at
        ``MAX_RECENT_PROJECTS``. Returns the new list.
        """
        target = Path(path)
        if _is_transient(target):
            # A project written into the OS temp directory is scratch work --
            # a test run, or an export staging area. Offering it later only
            # produces a "file not found" once the directory is cleaned up.
            return self.recent_projects()
        key = normalise_key(target)
        kept: list[Path] = [target]
        for existing in self.recent_projects():
            if len(kept) >= MAX_RECENT_PROJECTS:
                break
            if normalise_key(existing) == key:
                continue
            if not self._exists(existing):
                continue
            kept.append(existing)
        self._write_recent(kept)
        return kept

    def remove_recent_project(self, path: Path | str) -> list[Path]:
        """Forget one entry (used by 'Remove from list' and by a failed open)."""
        key = normalise_key(path)
        kept = [p for p in self.recent_projects() if normalise_key(p) != key]
        self._write_recent(kept)
        return kept

    def clear_recent_projects(self) -> None:
        self._remove(_K_RECENT_PROJECTS)

    def _write_recent(self, paths: Iterable[Path]) -> None:
        payload = [str(p) for p in list(paths)[:MAX_RECENT_PROJECTS]]
        self._set(_K_RECENT_PROJECTS, json.dumps(payload, ensure_ascii=False))

    @staticmethod
    def _exists(path: Path) -> bool:
        try:
            return path.exists()
        except OSError:
            return False

    # -- window / layout state ---------------------------------------------

    def save_window_state(self, geometry: bytes, state: bytes) -> None:
        """Persist ``QMainWindow.saveGeometry()`` / ``saveState()`` blobs.

        Stored base64-encoded so the value survives every ``QSettings`` backend
        (registry, ini, plist) identically instead of depending on Qt's
        per-format ``QByteArray`` escaping.
        """
        try:
            self._set(
                _K_WINDOW_GEOMETRY,
                base64.b64encode(_to_bytes(geometry)).decode("ascii"),
            )
            self._set(_K_WINDOW_STATE, base64.b64encode(_to_bytes(state)).decode("ascii"))
        except (TypeError, ValueError) as exc:
            logger.warning("Could not encode window state: %s", exc)

    def window_state(self) -> tuple[bytes | None, bytes | None]:
        """``(geometry, state)``; either element is ``None`` when unavailable."""
        return self._decode_blob(_K_WINDOW_GEOMETRY), self._decode_blob(_K_WINDOW_STATE)

    def clear_window_state(self) -> None:
        """Used by 'Reset layout' - the next launch starts from the default size."""
        self._remove(_K_WINDOW_GEOMETRY)
        self._remove(_K_WINDOW_STATE)

    def _decode_blob(self, key: str) -> bytes | None:
        raw = self._raw(key)
        if raw is None:
            return None
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw)
        try:
            return base64.b64decode(str(raw).encode("ascii"), validate=True)
        except Exception:  # noqa: BLE001 - a corrupt blob just means "no saved layout"
            logger.debug("Ignoring corrupt window-state value at %s", key)
            return None

    def save_splitter(self, name: str, sizes: list[int]) -> None:
        """Remember one splitter's handle positions by logical name."""
        try:
            safe = [int(size) for size in sizes]
        except (TypeError, ValueError):
            logger.debug("Ignoring non-integer splitter sizes for %s", name)
            return
        self._set(_SPLITTER_PREFIX + str(name), json.dumps(safe))

    def splitter(self, name: str) -> list[int]:
        """Stored sizes for ``name``; an empty list means 'use the layout default'."""
        stored = self._get_json(_SPLITTER_PREFIX + str(name), [])
        if not isinstance(stored, list):
            return []
        sizes: list[int] = []
        for item in stored:
            try:
                sizes.append(int(item))
            except (TypeError, ValueError):
                return []
        return sizes if all(size >= 0 for size in sizes) else []

    # -- credentials --------------------------------------------------------

    def api_key(self, server_id: str) -> str:
        """Stored credential for a model server id (empty when unknown).

        Keys live here rather than in the project file so a ``.lfproj`` can be
        shared without leaking a secret. The value is base64-obfuscated, which
        only keeps it out of plain sight in a registry export - it is *not*
        encryption and must never be described as such.
        """
        raw = self._raw(_CREDENTIAL_PREFIX + str(server_id))
        if raw is None:
            return ""
        try:
            return base64.b64decode(str(raw).encode("ascii"), validate=True).decode("utf-8")
        except Exception:  # noqa: BLE001 - never log the value itself
            logger.debug("Stored credential for server %s is unreadable", server_id)
            return ""

    def set_api_key(self, server_id: str, api_key: str) -> None:
        key = _CREDENTIAL_PREFIX + str(server_id)
        if not api_key:
            self._remove(key)
            return
        self._set(key, base64.b64encode(str(api_key).encode("utf-8")).decode("ascii"))

    def remove_api_key(self, server_id: str) -> None:
        self._remove(_CREDENTIAL_PREFIX + str(server_id))

    def clear_api_keys(self) -> None:
        """Forget every stored credential (offered in the settings dialog)."""
        self._remove(_CREDENTIAL_PREFIX.rstrip("/"))

    # -- shortcuts ----------------------------------------------------------

    def shortcut(self, action_id: str) -> str:
        """Effective key sequence for ``action_id`` (user override, else default)."""
        stored = self._raw(_SHORTCUT_PREFIX + str(action_id))
        if stored is not None:
            text = str(stored).strip()
            if text:
                return text
            # An explicitly stored empty string means "deliberately unbound".
            if str(action_id) in DEFAULT_SHORTCUTS:
                return ""
        return DEFAULT_SHORTCUTS.get(str(action_id), "")

    def set_shortcut(self, action_id: str, sequence: str) -> None:
        """Override one binding. Passing the default value removes the override."""
        key = _SHORTCUT_PREFIX + str(action_id)
        text = str(sequence or "").strip()
        default = DEFAULT_SHORTCUTS.get(str(action_id))
        if default is not None and _canonical_sequence(text) == _canonical_sequence(default):
            self._remove(key)
            return
        self._set(key, text)

    def all_shortcuts(self) -> dict[str, str]:
        """Every known action id mapped to its effective sequence.

        Includes ids the user has bound that are not in
        :data:`DEFAULT_SHORTCUTS`, so an override left behind by a renamed
        action stays visible - and removable - in the settings UI.
        """
        result: dict[str, str] = dict(DEFAULT_SHORTCUTS)
        for action_id in self._stored_shortcut_ids():
            result[action_id] = self.shortcut(action_id)
        return result

    def reset_shortcuts(self, action_id: str | None = None) -> None:
        """Drop overrides - all of them, or just one action's."""
        if action_id is None:
            self._remove(_SHORTCUT_PREFIX.rstrip("/"))
            logger.info("Keyboard shortcuts reset to defaults")
            return
        self._remove(_SHORTCUT_PREFIX + str(action_id))

    def shortcut_conflicts(self) -> dict[str, list[str]]:
        """``{sequence: [action_id, ...]}`` for every sequence bound more than once.

        Qt silently lets one duplicate win, so the settings dialog flags them
        instead of leaving the user to wonder why a key stopped working.
        Unbound actions (empty sequence) are never a conflict.
        """
        by_sequence: dict[str, tuple[str, list[str]]] = {}
        for action_id, sequence in sorted(self.all_shortcuts().items()):
            if not sequence:
                continue
            canonical = _canonical_sequence(sequence)
            display, actions = by_sequence.setdefault(canonical, (sequence, []))
            actions.append(action_id)
        return {
            display: actions for display, actions in by_sequence.values() if len(actions) > 1
        }

    def _stored_shortcut_ids(self) -> list[str]:
        group = _SHORTCUT_PREFIX.rstrip("/")
        try:
            self._settings.beginGroup(group)
            try:
                return [str(key) for key in self._settings.childKeys()]
            finally:
                self._settings.endGroup()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not enumerate stored shortcuts: %s", exc)
            return []

    # -- bulk helpers -------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        """Snapshot of the user-facing preferences, for the diagnostics report."""
        return {
            "theme_mode": self.theme_mode.value,
            "ui_scale": self.ui_scale,
            "autosave_enabled": self.autosave_enabled,
            "autosave_interval_seconds": self.autosave_interval_seconds,
            "thumbnail_size": self.thumbnail_size,
            "thumbnail_cache_limit": self.thumbnail_cache_limit,
            "confirm_annotation_delete": self.confirm_annotation_delete,
            "validate_before_export": self.validate_before_export,
            "log_level": self.log_level,
            "restore_last_project": self.restore_last_project,
            "show_toasts": self.show_toasts,
            "toast_duration_ms": self.toast_duration_ms,
            "batch_concurrency": self.batch_concurrency,
            "vision_max_edge": self.vision_max_edge,
            "vision_jpeg_quality": self.vision_jpeg_quality,
            "canvas_show_grid": self.canvas_show_grid,
            "canvas_show_labels": self.canvas_show_labels,
            "minimap_enabled": self.minimap_enabled,
            "crop_viewer_enabled": self.crop_viewer_enabled,
        }

    def update(self, values: Mapping[str, Any]) -> list[str]:
        """Apply a ``{property_name: value}`` mapping; returns the names applied.

        The settings dialog edits a plain dict and commits it in one call, so a
        failed coercion on one field must not abandon the rest.
        """
        applied: list[str] = []
        for name, value in values.items():
            descriptor = getattr(type(self), name, None)
            if not isinstance(descriptor, property) or descriptor.fset is None:
                logger.debug("Ignoring unknown setting %r", name)
                continue
            try:
                setattr(self, name, value)
            except (TypeError, ValueError) as exc:
                logger.warning("Rejected value %r for setting %s: %s", value, name, exc)
                continue
            applied.append(name)
        return applied

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Settings {APP_SHORT_NAME} at {self._settings.fileName()!r}>"
