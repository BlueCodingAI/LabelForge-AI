"""Loading, saving, migrating and autosaving ``.lfproj`` files.

Three invariants drive this module:

1. **A project file is shareable.** Credentials never reach the JSON; they are
   round-tripped through :class:`app.settings.Settings`, keyed by model-server
   id, so the user does not have to retype a key after a reload.
2. **A save is never half-written.** Writes go through
   :func:`app.utils.json_utils.write_json_atomic`, and the previous file is
   copied to ``<name>.lfproj.bak`` first, so a crash mid-save costs nothing.
3. **Autosave never touches the real file.** Recovery data is written beside
   the project as ``<name>.lfproj.autosave`` (or, for a project that has
   never been saved, into ``user_data_dir()/autosave/<project id>.lfproj``),
   so an autosave can always be discarded without losing the last real save.

Error convention: :meth:`ProjectService.load` and :meth:`ProjectService.save`
*raise* :class:`ProjectError` because the caller performed an explicit action
and must react. The background paths (:meth:`ProjectService.write_autosave`,
:meth:`ProjectService.discard_autosave`) never raise; they log and emit
:attr:`ProjectService.error` instead, because there is no user action to fail.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal
from pydantic import ValidationError

from app.constants import (
    APP_NAME,
    PROJECT_EXTENSIONS,
    PROJECT_FILE_EXTENSION,
    PROJECT_FORMAT_VERSION,
)
from app.models.annotation import utc_now
from app.models.model_config import default_prompt_library, example_model_config
from app.models.project import Project
from app.models.schema import default_schema
from app.settings import Settings
from app.utils.json_utils import JsonError, read_json, write_json_atomic
from app.utils.logging import get_logger
from app.utils.paths import ensure_dir, safe_long_path, user_data_dir

logger = get_logger(__name__)

__all__ = ["ProjectError", "ProjectService", "AUTOSAVE_SUFFIX", "BACKUP_SUFFIX"]

#: Appended to the project file name for crash-recovery snapshots.
AUTOSAVE_SUFFIX = ".autosave"

#: Appended to the project file name for the pre-overwrite copy.
BACKUP_SUFFIX = ".bak"

#: Keys the autosave payload carries in addition to the project itself.
#: ``Project`` ignores unknown keys, so an autosave still validates as a project.
_AUTOSAVE_ORIGIN_KEY = "_autosave_of"
_AUTOSAVE_TIME_KEY = "_autosave_at"


class ProjectError(RuntimeError):
    """A project file could not be read or written.

    The message is written for the user - it names the file and says what to do
    about it - so a dialog can display it verbatim.
    """

    def __init__(self, message: str, *, path: Path | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.path = path


class ProjectService(QObject):
    """Reads and writes ``.lfproj`` documents on behalf of the UI.

    The service owns no project state: it is a stateless converter between
    :class:`Project` objects and files, plus the credential side-channel. The
    live project lives in :class:`app.services.dataset_service.DatasetService`.
    """

    projectLoaded = pyqtSignal(object)  # Project
    projectSaved = pyqtSignal(object)  # Project
    error = pyqtSignal(str)

    def __init__(
        self,
        settings: Settings | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings or Settings.instance()

    @property
    def settings(self) -> Settings:
        return self._settings

    # ------------------------------------------------------------------
    # Creation
    # ------------------------------------------------------------------

    def new_project(self, name: str = "Untitled Project") -> Project:
        """Build an empty project seeded with usable defaults.

        A first-run user must be able to annotate immediately, so the project
        starts with the built-in schema, the built-in prompt library and one
        editable example model preset rather than empty lists.
        """
        project = Project(
            name=name.strip() or "Untitled Project",
            schema_def=default_schema(),
            prompts=default_prompt_library(),
            model_servers=[example_model_config()],
        )

        # New projects inherit the user's application-level preferences.
        project.autosave_enabled = self._settings.autosave_enabled
        project.autosave_interval_seconds = self._settings.autosave_interval_seconds
        project.batch_concurrency = self._settings.batch_concurrency
        project.ui_state.thumbnail_size = self._settings.thumbnail_size
        project.ui_state.show_minimap = self._settings.minimap_enabled
        project.ui_state.show_crop_viewer = self._settings.crop_viewer_enabled
        project.ui_state.show_labels_on_canvas = self._settings.canvas_show_labels

        default = project.default_model()
        project.ui_state.active_model_id = default.id if default is not None else None
        project.dirty = False
        logger.info("Created new project %r", project.name)
        return project

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, path: Path | str) -> Project:
        """Read a project file and return a fully resolved :class:`Project`.

        Relative image paths stored in the file are resolved against the
        project folder, so moving a project directory with its images intact
        keeps working.

        Raises:
            ProjectError: file missing, unreadable, malformed, not a project,
                or written by a newer application version.
        """
        target = self._normalise(path)
        project = self._read_project(target)

        self._settings.add_recent_project(target)
        self._settings.last_project_dir = target.parent

        logger.info(
            "Loaded project %r (%d images) from %s",
            project.name,
            len(project.dataset),
            target,
        )
        self.projectLoaded.emit(project)
        return project

    def _read_project(self, target: Path) -> Project:
        """Parse one document into a saved-looking :class:`Project`.

        Deliberately free of side effects: no signal, no recent-list entry, no
        remembered folder. :meth:`recover_autosave` reuses it precisely because
        a crash snapshot must never be advertised - or reopened later - under
        its own ``.autosave`` file name.
        """
        if not target.exists():
            raise ProjectError(
                f"Project file not found: {target}. It may have been moved, "
                f"renamed or deleted.",
                path=target,
            )

        data = self._read_document(target)
        version = self._read_format_version(data, target)

        if version > PROJECT_FORMAT_VERSION:
            raise ProjectError(
                f"{target.name} was created by a newer version of {APP_NAME} "
                f"(project format v{version}; this build reads up to "
                f"v{PROJECT_FORMAT_VERSION}). Update the application to open it.",
                path=target,
            )
        if version < PROJECT_FORMAT_VERSION:
            data = self._migrate(data)

        project = self._validate(data, target)
        project.file_path = target
        self._resolve_paths(project)
        self.restore_api_keys(project)
        project.mark_saved()
        return project

    def _read_document(self, target: Path) -> dict[str, Any]:
        try:
            data = read_json(target)
        except JsonError as exc:
            raise ProjectError(
                f"{target.name} is not readable as JSON: {exc}. Restore the "
                f"{target.name}{BACKUP_SUFFIX} backup if the file was truncated.",
                path=target,
            ) from exc
        except OSError as exc:  # pragma: no cover - read_json normally wraps these
            raise ProjectError(
                f"Cannot read {target.name}: {exc.strerror or exc}.", path=target
            ) from exc
        if not isinstance(data, dict):
            raise ProjectError(
                f"{target.name} does not contain a project object "
                f"(found a {type(data).__name__}).",
                path=target,
            )
        if "dataset" not in data and "schema_def" not in data:
            raise ProjectError(
                f"{target.name} does not look like a {APP_NAME} project file - "
                f"it has neither a 'dataset' nor a 'schema_def' section.",
                path=target,
            )
        return data

    @staticmethod
    def _read_format_version(data: dict[str, Any], target: Path) -> int:
        raw = data.get("format_version", PROJECT_FORMAT_VERSION)
        try:
            return int(float(str(raw)))
        except (TypeError, ValueError) as exc:
            raise ProjectError(
                f"{target.name} declares an unreadable format version ({raw!r}).",
                path=target,
            ) from exc

    @staticmethod
    def _validate(data: dict[str, Any], target: Path) -> Project:
        try:
            return Project.model_validate(data)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in err.get('loc', ())) or 'project'}: "
                f"{err.get('msg', 'invalid value')}"
                for err in exc.errors()[:3]
            )
            more = "" if exc.error_count() <= 3 else f" (+{exc.error_count() - 3} more)"
            raise ProjectError(
                f"{target.name} is a project file but its contents are invalid - "
                f"{details}{more}.",
                path=target,
            ) from exc

    @staticmethod
    def _resolve_paths(project: Project) -> None:
        """Turn stored relative image paths back into absolute ones."""
        for record in project.dataset.images:
            record.file_path = project.resolve_relative(record.file_path)
            if record.source_annotation_path is not None:
                record.source_annotation_path = project.resolve_relative(
                    record.source_annotation_path
                )

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def save(self, project: Project, path: Path | None = None) -> Path:
        """Write ``project`` to ``path`` (or its existing path) atomically.

        Image paths that live under the project folder are stored relative to
        it, and every ``api_key`` is stripped from the document and pushed into
        the local settings store instead.

        Returns:
            The path actually written.

        Raises:
            ProjectError: when no destination is known or the write fails.
        """
        target = self._resolve_save_target(project, path)
        previous_autosave = self.autosave_path(project)

        # Persist credentials before they are stripped from the payload.
        self.store_api_keys(project)
        data = self._serialise(project, target)

        self._backup_existing(target)
        try:
            write_json_atomic(target, data, indent=2)
        except OSError as exc:
            raise ProjectError(
                f"Cannot write {target.name} to {target.parent}: "
                f"{exc.strerror or exc}. Check the folder exists and is writable.",
                path=target,
            ) from exc

        project.file_path = target
        project.mark_saved()

        # The last real save supersedes any recovery snapshot, including the
        # one belonging to the pre-Save-As location.
        self._remove_file(previous_autosave)
        self.discard_autosave(project)

        self._settings.add_recent_project(target)
        self._settings.last_project_dir = target.parent

        logger.info("Saved project %r (%d images) to %s", project.name, len(project.dataset), target)
        self.projectSaved.emit(project)
        return target

    def _resolve_save_target(self, project: Project, path: Path | None) -> Path:
        candidate = path if path is not None else project.file_path
        if candidate is None:
            raise ProjectError(
                "This project has never been saved - choose a location with "
                "Save As before saving."
            )
        target = self._normalise(candidate)
        # A project opened from an older extension keeps being written in
        # place; appending the current one would silently leave the original
        # behind as a stale second copy. Save As is where a file moves forward
        # to the current extension.
        if target.suffix.lower() not in PROJECT_EXTENSIONS:
            target = target.with_name(target.name + PROJECT_FILE_EXTENSION)
        try:
            ensure_dir(target.parent)
        except OSError as exc:
            raise ProjectError(
                f"Cannot create the folder {target.parent}: {exc.strerror or exc}.",
                path=target,
            ) from exc
        return target

    def _serialise(self, project: Project, target: Path | None) -> dict[str, Any]:
        """Build the JSON document for ``project`` as if saved at ``target``.

        Works on a deep copy so that redaction, path rewriting and clearing the
        dirty flags never disturb the live project the user is editing.
        """
        snapshot = project.model_copy(deep=True)
        snapshot.file_path = target
        snapshot.dirty = False
        snapshot.dataset.mark_all_clean()
        snapshot.model_servers = [server.redacted() for server in snapshot.model_servers]

        data: dict[str, Any] = snapshot.model_dump(mode="json")
        data["format_version"] = PROJECT_FORMAT_VERSION

        # Rewrite paths on the dumped dict rather than on the model, so the
        # file keeps forward slashes instead of Windows separators.
        images = data.get("dataset", {}).get("images", [])
        for entry, record in zip(images, snapshot.dataset.images):
            entry["file_path"] = snapshot.relativize(record.file_path)
            if record.source_annotation_path is not None:
                entry["source_annotation_path"] = snapshot.relativize(
                    record.source_annotation_path
                )

        # Belt and braces: never let a credential reach the document, whatever
        # a future change to ``redacted()`` does.
        for entry in data.get("model_servers", []):
            if isinstance(entry, dict):
                entry["api_key"] = ""
        return data

    def _backup_existing(self, target: Path) -> None:
        """Copy the current file to ``<name>.lfproj.bak`` before overwriting."""
        if not target.exists():
            return
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        try:
            shutil.copy2(safe_long_path(target), safe_long_path(backup))
        except OSError as exc:
            # A failed backup must not block the save itself.
            logger.warning("Could not create backup %s: %s", backup.name, exc)

    # ------------------------------------------------------------------
    # Credentials
    # ------------------------------------------------------------------

    def store_api_keys(self, project: Project) -> int:
        """Copy every model-server credential into the local settings store.

        Returns the number of keys stored. Values are never logged.
        """
        stored = 0
        for server in project.model_servers:
            if server.api_key:
                self._settings.set_api_key(server.id, server.api_key)
                stored += 1
        if stored:
            logger.debug("Stored %d model credential(s) outside the project file", stored)
        return stored

    def restore_api_keys(self, project: Project) -> int:
        """Re-attach locally stored credentials to a freshly loaded project.

        Only empty keys are filled, so a key typed in this session is never
        overwritten by a stale stored one. Returns the number restored.
        """
        restored = 0
        for server in project.model_servers:
            if server.api_key:
                continue
            key = self._settings.api_key(server.id)
            if key:
                server.api_key = key
                restored += 1
        if restored:
            logger.debug("Restored %d model credential(s) from local settings", restored)
        return restored

    # ------------------------------------------------------------------
    # Autosave
    # ------------------------------------------------------------------

    def autosave_path(self, project: Project) -> Path:
        """Where ``project``'s recovery snapshot lives.

        Saved projects get a sibling file so the snapshot travels with the
        project folder; a never-saved project has nowhere to live yet, so its
        snapshot goes to the per-user data directory keyed by project id.
        """
        if project.file_path is not None:
            return project.file_path.with_name(project.file_path.name + AUTOSAVE_SUFFIX)
        return self.autosave_dir() / f"{project.id}{PROJECT_FILE_EXTENSION}"

    @staticmethod
    def autosave_dir() -> Path:
        """Directory holding snapshots of projects that have never been saved."""
        return user_data_dir() / "autosave"

    def write_autosave(self, project: Project) -> Path | None:
        """Write a recovery snapshot without touching the real project file.

        Never raises: autosave runs on a timer, and a transient failure (a
        locked file, a full disk) must not interrupt editing. Returns the path
        written, or ``None`` on failure.
        """
        target = self.autosave_path(project)
        try:
            ensure_dir(target.parent)
            data = self._serialise(project, project.file_path)
            data[_AUTOSAVE_ORIGIN_KEY] = (
                str(project.file_path) if project.file_path is not None else ""
            )
            data[_AUTOSAVE_TIME_KEY] = utc_now().isoformat()
            write_json_atomic(target, data, indent=2)
        except (OSError, JsonError, ValueError) as exc:
            message = (
                f"Autosave failed for {project.display_name}: {exc}. "
                f"Your work is still in memory - use Save to write it out."
            )
            logger.warning(message)
            self.error.emit(message)
            return None
        logger.debug("Autosaved %s", target.name)
        return target

    def find_autosave(self, path: Path | str) -> Path | None:
        """Return the recovery snapshot for ``path`` when it is worth offering.

        A snapshot older than the project file itself is stale (the user saved
        after it was written) and is not offered.
        """
        project_file = self._normalise(path)
        candidate = project_file.with_name(project_file.name + AUTOSAVE_SUFFIX)
        try:
            if not candidate.is_file():
                return None
            if project_file.is_file() and candidate.stat().st_mtime <= project_file.stat().st_mtime:
                return None
        except OSError as exc:
            logger.debug("Could not inspect autosave %s: %s", candidate.name, exc)
            return None
        return candidate

    def orphan_autosaves(self) -> list[Path]:
        """Snapshots of projects that were never saved, newest first.

        These have no project file to sit beside, so the launcher offers them
        explicitly rather than discovering them from a recent-projects entry.
        """
        directory = self.autosave_dir()
        try:
            if not directory.is_dir():
                return []
            files = [
                p
                for p in directory.iterdir()
                if p.is_file() and p.suffix.lower() == PROJECT_FILE_EXTENSION
            ]
        except OSError as exc:
            logger.debug("Could not list autosave directory: %s", exc)
            return []
        files.sort(key=lambda p: self._mtime(p), reverse=True)
        return files

    def autosave_info(self, path: Path | str) -> tuple[Path | None, datetime | None]:
        """``(original project path, snapshot timestamp)`` for a snapshot file.

        Both elements are ``None`` when the file is unreadable or was written
        by an older build that did not record the origin.
        """
        try:
            data = read_json(path)
        except (JsonError, OSError):
            return None, None
        if not isinstance(data, dict):
            return None, None
        origin_text = str(data.get(_AUTOSAVE_ORIGIN_KEY, "") or "")
        origin = Path(origin_text) if origin_text else None
        stamp: datetime | None = None
        raw_time = data.get(_AUTOSAVE_TIME_KEY)
        if raw_time:
            try:
                stamp = datetime.fromisoformat(str(raw_time))
            except ValueError:
                stamp = None
        return origin, stamp

    def recover_autosave(self, path: Path | str) -> Project:
        """Load a snapshot and present it as unsaved edits to the real project.

        The returned project points at the *original* file (so Save overwrites
        the right document) and is marked dirty, because the snapshot by
        definition contains changes that were never saved. ``projectLoaded``
        is emitted once, after that correction - never with the snapshot's own
        path - and the snapshot never enters the recent-projects list.

        Raises:
            ProjectError: same failure modes as :meth:`load`.
        """
        snapshot_path = self._normalise(path)
        origin, _ = self.autosave_info(snapshot_path)
        project = self._read_project(snapshot_path)
        if origin is not None and str(origin):
            project.file_path = origin
        elif snapshot_path.name.endswith(AUTOSAVE_SUFFIX):
            project.file_path = snapshot_path.with_name(
                snapshot_path.name[: -len(AUTOSAVE_SUFFIX)]
            )
        else:
            # A snapshot of a project that was never saved: Save must prompt
            # for a location rather than write back into the autosave folder.
            project.file_path = None
        # Image paths are already absolute - ``_read_project`` resolved them
        # against the snapshot's folder, which for a sibling snapshot *is* the
        # project folder - so re-resolving against ``origin`` would be a no-op.
        project.dirty = True
        logger.info("Recovered project %r from %s", project.name, snapshot_path.name)
        self.projectLoaded.emit(project)
        return project

    def discard_autosave(self, project: Project) -> None:
        """Delete ``project``'s snapshot(s); never raises.

        Both possible locations are cleared, because a project that was saved
        for the first time during this session may have left a snapshot behind
        in the per-user autosave directory.
        """
        self._remove_file(self.autosave_path(project))
        self._remove_file(self.autosave_dir() / f"{project.id}{PROJECT_FILE_EXTENSION}")

    def _remove_file(self, path: Path | None) -> None:
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            message = f"Could not delete {path.name}: {exc.strerror or exc}."
            logger.warning(message)
            self.error.emit(message)

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def _migrate(self, data: dict[str, Any]) -> dict[str, Any]:
        """Upgrade an older document to the current format.

        There is only one released format so far, so this stamps the current
        version and logs the upgrade. Future steps go here as
        ``if version < N: ...`` blocks applied in order, each one operating on
        the plain dict *before* validation - that is the only place where an
        old field name can still be seen.
        """
        version = int(data.get("format_version", 1) or 1)
        upgraded = dict(data)
        logger.info(
            "Migrating project document from format v%d to v%d",
            version,
            PROJECT_FORMAT_VERSION,
        )
        # (no structural changes required for v1 documents)
        upgraded["format_version"] = PROJECT_FORMAT_VERSION
        return upgraded

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(path: Path | str) -> Path:
        """Absolute, symlink-free path used for identity comparisons."""
        candidate = Path(path).expanduser()
        try:
            return candidate.resolve(strict=False)
        except (OSError, RuntimeError):
            return candidate.absolute()

    @staticmethod
    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0
