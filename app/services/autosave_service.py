"""Periodic crash-recovery saves (spec 21).

Two guarantees shape this module:

* **Autosave never writes the user's own files.** The interval tick writes only
  to the separate autosave location owned by the project service. The real
  ``.lfproj`` is touched in exactly one place - :meth:`save_before_navigation`,
  and only for an already-saved project whose owner has autosave switched on.
  Imported source JSON is never touched at all.
* **A failing disk must not become a nuisance.** A failed write is reported
  once with an actionable message, the timer keeps running, and after three
  consecutive failures the interval backs off exponentially (capped by
  ``MAX_AUTOSAVE_INTERVAL_SECONDS``) so a full disk cannot spam a toast every
  30 seconds.

The project service is referenced through a :class:`ProjectWriter` protocol
rather than a concrete import: autosave only needs two methods from it, and the
looser coupling keeps this module importable in headless tests.
"""

from __future__ import annotations

import errno
import inspect
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal, pyqtSlot

from app.constants import (
    DEFAULT_AUTOSAVE_INTERVAL_SECONDS,
    MAX_AUTOSAVE_INTERVAL_SECONDS,
    MIN_AUTOSAVE_INTERVAL_SECONDS,
)
from app.models.annotation import utc_now
from app.models.project import Project
from app.services.dataset_service import DatasetService
from app.utils.logging import get_logger

__all__ = [
    "AutosaveService",
    "AutosaveUnavailableError",
    "AutosaveWriteError",
    "ProjectWriter",
]

logger = get_logger(__name__)

#: Consecutive failures tolerated before the interval starts backing off.
FAILURE_BACKOFF_THRESHOLD: int = 3

#: Upper bound on the backoff multiplier, so the interval cannot explode.
MAX_BACKOFF_FACTOR: int = 64


class AutosaveUnavailableError(RuntimeError):
    """Raised when the injected project service cannot autosave at all.

    This is a wiring bug rather than a disk problem, so the service reports it
    once and stops the timer instead of retrying forever.
    """


class AutosaveWriteError(RuntimeError):
    """The project service declined to write the recovery snapshot.

    ``ProjectService.write_autosave`` is documented never to raise - it logs,
    emits its own ``error`` signal and returns ``None``. Without this
    translation a failed write would look exactly like a successful one here,
    so the status bar would report "Autosaved" against a full disk and the
    failure backoff would never engage.
    """


@runtime_checkable
class ProjectWriter(Protocol):
    """The slice of ``ProjectService`` that autosave depends on."""

    def write_autosave(self, project: Project) -> Path | None:
        """Write the crash-recovery copy; never the user's project file.

        Returns the path written. Implementations that swallow their own IO
        errors report the failure by returning ``None``; this service turns
        that into an :class:`AutosaveWriteError` so both styles behave alike.
        """

    def save(self, project: Project, path: Path | None = ...) -> Path:
        """Write the real ``.lfproj``."""


class AutosaveService(QObject):
    """Interval autosave plus save-on-navigate."""

    autosaved = pyqtSignal(object)  # Path | None - what was written
    autosaveFailed = pyqtSignal(str)  # actionable message
    statusChanged = pyqtSignal(str)  # short status-bar text

    def __init__(
        self,
        dataset_service: DatasetService,
        project_service: ProjectWriter,
        parent: QObject | None = None,
        *,
        interval_seconds: int = DEFAULT_AUTOSAVE_INTERVAL_SECONDS,
        enabled: bool = True,
    ) -> None:
        super().__init__(parent)
        self._dataset_service = dataset_service
        self._project_service = project_service

        self._interval = _clamp_interval(interval_seconds)
        self._effective_interval = self._interval
        self._enabled = bool(enabled)
        self._started = False
        self._busy = False
        self._consecutive_failures = 0
        self._last_autosave_time: datetime | None = None
        self._last_error: str | None = None
        #: Cached result of inspecting ``project_service.save``.
        self._save_takes_path: bool | None = None

        self._timer = QTimer(self)
        self._timer.setSingleShot(False)
        # Autosave is not latency-sensitive; a coarse timer lets the OS group
        # the wakeup with others and keeps laptops out of a busy loop.
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(self._effective_interval * 1000)
        self._timer.timeout.connect(self._on_timeout)

        # The interval and the on/off switch live on the project, so adopt them
        # whenever a different project is installed.
        dataset_service.projectChanged.connect(self._on_project_changed)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._timer.isActive()

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def interval_seconds(self) -> int:
        """The configured interval, ignoring any failure backoff."""
        return self._interval

    @property
    def effective_interval_seconds(self) -> int:
        """The interval actually in use, including failure backoff."""
        return self._effective_interval

    @property
    def last_autosave_time(self) -> datetime | None:
        """UTC timestamp of the last successful write, or ``None``."""
        return self._last_autosave_time

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Begin (or resume) periodic autosaving."""
        self._started = True
        if not self._enabled:
            self._timer.stop()
            self.statusChanged.emit("Autosave is off")
            return
        self._timer.start(self._effective_interval * 1000)
        self.statusChanged.emit(f"Autosave on - every {self._effective_interval}s")

    def stop(self) -> None:
        """Stop the timer. Pending edits are left dirty for the caller."""
        self._started = False
        self._timer.stop()
        self.statusChanged.emit("Autosave is off")

    def set_interval(self, seconds: int) -> int:
        """Set the tick interval (clamped to the supported range).

        Returns the value actually applied so a settings dialog can echo the
        clamped number back to the user.
        """
        self._interval = _clamp_interval(seconds)
        self._consecutive_failures = 0
        self._apply_interval()
        if self._started and self._enabled:
            self.statusChanged.emit(f"Autosave on - every {self._effective_interval}s")
        return self._interval

    def set_enabled(self, enabled: bool) -> None:
        """Turn autosave on or off without forgetting the configured interval."""
        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        self._enabled = enabled
        if not enabled:
            self._timer.stop()
            self.statusChanged.emit("Autosave is off")
        elif self._started:
            self._timer.start(self._effective_interval * 1000)
            self.statusChanged.emit(f"Autosave on - every {self._effective_interval}s")

    def trigger_now(self) -> bool:
        """Autosave immediately if anything is dirty.

        Returns ``True`` when a file was written. Used by the "save now"
        shortcut and before long-running batch AI runs.
        """
        return self._autosave_cycle(reason="manual")

    # ------------------------------------------------------------------
    # Save paths
    # ------------------------------------------------------------------

    def save_before_navigation(self) -> bool:
        """Persist dirty annotations before the user moves to another image.

        A project that already lives on disk and has autosave enabled gets a
        genuine save, because that is what the user expects from "it saves when
        I change images". Anything else - an unsaved project, or autosave
        switched off - falls back to the crash-recovery copy, which is never
        the user's own file. Returns whether anything was written.
        """
        service = self._dataset_service
        project = service.project
        if project is None or not service.has_unsaved_changes:
            return False
        if self._busy:
            logger.debug("save_before_navigation skipped: a save is already running")
            return False

        real_save = bool(self._enabled and project.is_saved)
        path: Path | None = None
        self._busy = True
        try:
            path = self._call_save(project) if real_save else self._call_write_autosave(project)
        except AutosaveUnavailableError as exc:
            self._handle_unavailable(exc)
            return False
        except Exception as exc:  # noqa: BLE001 - a save failure is never fatal
            self._handle_failure(exc, project)
            return False
        finally:
            self._busy = False

        if real_save:
            # Clear the dirty flags so the next navigation does not re-save the
            # whole project; the undo stack is marked clean too.
            try:
                service.mark_saved()
            except Exception as exc:  # noqa: BLE001 - bookkeeping must not throw here
                logger.exception("mark_saved failed after navigation save: %s", exc)
        self._handle_success(path, real_save=real_save)
        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _on_timeout(self) -> None:
        """Timer slot: must never raise into the Qt event loop."""
        try:
            self._autosave_cycle(reason="interval")
        except Exception as exc:  # noqa: BLE001 - belt and braces
            logger.exception("autosave tick failed: %s", exc)
            self.autosaveFailed.emit(f"Autosave failed unexpectedly: {exc}")

    def _autosave_cycle(self, *, reason: str) -> bool:
        """One autosave attempt against the crash-recovery file."""
        if self._busy:
            # A slow save (network drive, huge dataset) must not overlap the
            # next tick; skipping is harmless because the data is still dirty.
            logger.debug("autosave (%s) skipped: previous save still running", reason)
            return False

        service = self._dataset_service
        project = service.project
        if project is None or not service.has_unsaved_changes:
            return False

        path: Path | None = None
        self._busy = True
        try:
            path = self._call_write_autosave(project)
        except AutosaveUnavailableError as exc:
            self._handle_unavailable(exc)
            return False
        except Exception as exc:  # noqa: BLE001 - keep the timer alive
            self._handle_failure(exc, project)
            return False
        finally:
            self._busy = False

        self._handle_success(path, real_save=False)
        return True

    def _handle_success(self, path: Path | None, *, real_save: bool) -> None:
        self._consecutive_failures = 0
        self._last_error = None
        self._last_autosave_time = utc_now()
        self._apply_interval()
        stamp = self._last_autosave_time.astimezone().strftime("%H:%M:%S")
        name = path.name if isinstance(path, Path) else "project"
        verb = "Saved" if real_save else "Autosaved"
        logger.debug("%s %s", verb.lower(), path)
        self.autosaved.emit(path)
        self.statusChanged.emit(f"{verb} {name} at {stamp}")

    def _handle_failure(self, exc: BaseException, project: Project) -> None:
        self._consecutive_failures += 1
        message = _describe_failure(exc, project)
        self._last_error = message
        logger.error(
            "autosave failure #%d: %s", self._consecutive_failures, message, exc_info=exc
        )
        self._apply_interval()
        self.autosaveFailed.emit(message)
        if self._consecutive_failures >= FAILURE_BACKOFF_THRESHOLD:
            self.statusChanged.emit(
                f"Autosave failing - retrying every {self._effective_interval}s"
            )
        else:
            self.statusChanged.emit("Autosave failed - will retry")

    def _handle_unavailable(self, exc: AutosaveUnavailableError) -> None:
        """A missing project-service method is a wiring bug: stop retrying."""
        message = str(exc)
        self._last_error = message
        logger.error("autosave disabled: %s", message)
        self._timer.stop()
        self._started = False
        self.autosaveFailed.emit(message)
        self.statusChanged.emit("Autosave unavailable")

    def _apply_interval(self) -> None:
        """Recompute the effective interval, applying failure backoff."""
        if self._consecutive_failures >= FAILURE_BACKOFF_THRESHOLD:
            steps = self._consecutive_failures - FAILURE_BACKOFF_THRESHOLD
            factor = min(MAX_BACKOFF_FACTOR, 2 ** (steps + 2))
            interval = min(MAX_AUTOSAVE_INTERVAL_SECONDS, self._interval * factor)
        else:
            interval = self._interval
        if interval == self._effective_interval:
            return
        self._effective_interval = interval
        if self._timer.isActive():
            self._timer.start(interval * 1000)
        else:
            self._timer.setInterval(interval * 1000)

    @pyqtSlot(object)
    def _on_project_changed(self, project: object) -> None:
        """Adopt the newly loaded project's autosave preferences."""
        try:
            if not isinstance(project, Project):
                return
            self._consecutive_failures = 0
            self._last_error = None
            self._last_autosave_time = None
            self._save_takes_path = None
            self._interval = _clamp_interval(project.autosave_interval_seconds)
            self._apply_interval()
            self.set_enabled(project.autosave_enabled)
            if self._started and self._enabled and not self._timer.isActive():
                self._timer.start(self._effective_interval * 1000)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            logger.exception("failed to adopt autosave settings: %s", exc)

    # -- project-service adapters --------------------------------------

    def _call_write_autosave(self, project: Project) -> Path:
        writer = getattr(self._project_service, "write_autosave", None)
        if not callable(writer):
            raise AutosaveUnavailableError(
                "Autosave is not available: the project service has no "
                "write_autosave(project) method."
            )
        written = _coerce_path(writer(project))
        if written is None:
            # A falsy return is the project service's way of reporting a
            # failed write; treat it as one so the backoff and the error
            # message behave the same as for a raised OSError.
            raise AutosaveWriteError(
                f"Autosave failed for {project.display_name}: the recovery "
                "snapshot could not be written. Check that the project folder "
                "still exists and the drive has free space - your work is "
                "still in memory, so use Save to write it out."
            )
        return written

    def _call_save(self, project: Project) -> Path | None:
        saver = getattr(self._project_service, "save", None)
        if not callable(saver):
            raise AutosaveUnavailableError(
                "Cannot save: the project service has no save(project) method."
            )
        if self._save_takes_path is None:
            self._save_takes_path = _requires_two_arguments(saver)
        result = saver(project, project.file_path) if self._save_takes_path else saver(project)
        return _coerce_path(result) or project.file_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clamp_interval(seconds: Any) -> int:
    """Keep the interval inside the supported range, whatever a caller passes."""
    try:
        value = int(seconds)
    except (TypeError, ValueError):
        value = DEFAULT_AUTOSAVE_INTERVAL_SECONDS
    return max(MIN_AUTOSAVE_INTERVAL_SECONDS, min(MAX_AUTOSAVE_INTERVAL_SECONDS, value))


def _coerce_path(value: Any) -> Path | None:
    """Accept whatever the project service returns and normalise it to a Path."""
    if isinstance(value, Path):
        return value
    if isinstance(value, str) and value:
        return Path(value)
    return None


def _requires_two_arguments(func: Callable[..., Any]) -> bool:
    """True when ``func`` needs an explicit destination path.

    ``ProjectService.save`` is written by another module; accepting both
    ``save(project)`` and ``save(project, path)`` avoids a hard coupling to one
    particular signature.
    """
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):  # builtins / C callables
        return False
    required = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and parameter.default is inspect.Parameter.empty
    ]
    return len(required) >= 2


def _describe_failure(exc: BaseException, project: Project) -> str:
    """Turn an exception into something the user can act on."""
    # ``AutosaveWriteError`` and ``ProjectService.ProjectError`` are both
    # written for the user already (they name the file and say what to do), so
    # prefixing them again would read as two stacked error messages.
    if isinstance(exc, AutosaveWriteError):
        return str(exc)
    ready = getattr(exc, "message", None)
    if isinstance(ready, str) and ready.strip():
        return ready
    target = getattr(exc, "filename", None)
    if not target:
        target = str(project.file_path) if project.file_path is not None else "the autosave folder"
    if isinstance(exc, PermissionError):
        return (
            f"Autosave failed: {target} is not writable - close it in any other "
            "program, or check the folder permissions."
        )
    if isinstance(exc, FileNotFoundError):
        return (
            f"Autosave failed: {target} is gone - the folder may have been moved "
            "or a removable drive disconnected."
        )
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOSPC:
            return (
                f"Autosave failed: no free space left on the drive holding {target}. "
                "Free some space and the next attempt will succeed."
            )
        if exc.errno == errno.EACCES:
            return (
                f"Autosave failed: access denied writing {target} - check the "
                "folder permissions."
            )
        detail = exc.strerror or str(exc)
        return f"Autosave failed writing {target}: {detail}"
    return f"Autosave failed: {exc}"
