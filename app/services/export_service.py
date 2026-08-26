"""Dataset export: four output layouts, a dry-run preview and a run manifest.

Why the module is shaped this way:

* Export is the only place where the application writes bulk user data
  *outside* the project folder, so every destination path is sanitised,
  resolved and proven to sit inside the chosen output folder before a byte is
  written. A source image is never overwritten, even when the user points the
  export at the folder the images came from.
* Copying thousands of files takes time, so the run reports progress per file
  and is cancellable. Cancelling deliberately leaves the files already written
  in place - deleting a half-finished export would surprise a user more than
  reporting partial counts does.
* :meth:`ExportService.preview` answers "what would happen" without touching
  the disk, so the export dialog can show filename collisions and
  source/destination overlaps *before* the user commits.

Threading: :meth:`ExportService.export` is synchronous and side-effect free
apart from its writes, which makes it directly testable.
:meth:`ExportService.run_async` runs that same function on the global
``QThreadPool`` and translates it into the ``progress``/``finished``/``failed``
signal trio the UI binds to.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from app.constants import (
    APP_NAME,
    APP_VERSION,
    ExportFormat,
    ReviewState,
    Severity,
)
from app.models.dataset import ImageRecord
from app.models.project import ExportConfig, Project
from app.utils.json_utils import to_jsonable, write_json_atomic, write_jsonl_atomic
from app.utils.logging import get_logger
from app.utils.paths import (
    ensure_dir,
    human_size,
    is_within,
    normalise_key,
    relative_or_absolute,
    safe_long_path,
    same_path,
    sanitize_filename,
    unique_path,
)

logger = get_logger(__name__)

__all__ = [
    "ExportPreview",
    "ExportResult",
    "ExportService",
    "MANIFEST_FILE_NAME",
    "DATASET_JSON_NAME",
    "DATASET_JSONL_NAME",
]

#: Name of the run report written when ``ExportConfig.write_manifest`` is set.
MANIFEST_FILE_NAME = "dataset_manifest.json"

DATASET_JSON_NAME = "dataset.json"
DATASET_JSONL_NAME = "dataset.jsonl"

#: Same placeholder dialect as :class:`app.models.model_config.PromptTemplate`.
_PLACEHOLDER_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")

#: Config keys whose value must never reach the manifest on disk.
_SECRET_KEY_RE = re.compile(r"(api_?key|token|secret|password|credential)", re.IGNORECASE)

#: How many records to inspect when estimating the size of an export.
_ESTIMATE_SAMPLE = 64

#: Review states accepted when ``ExportConfig.only_reviewed`` is on.
_REVIEWED_STATES = (ReviewState.REVIEWED, ReviewState.APPROVED)

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ExportPreview:
    """What an export *would* do, computed without writing anything.

    ``conflicts`` is the interesting field: it lists what a user should look at
    before pressing Export - duplicate output filenames that will be
    disambiguated, images whose destination is the source file itself, and
    output folders that overlap the dataset's source folders.
    """

    image_count: int = 0
    annotation_count: int = 0
    validation_errors: int = 0
    validation_warnings: int = 0
    destination: Path = Path()
    format: ExportFormat = ExportFormat.IMAGES_AND_JSON
    estimated_bytes: int = 0
    skipped_images: int = 0
    conflicts: list[str] = field(default_factory=list)

    def summary_lines(self) -> list[str]:
        """Human-readable lines for the export dialog's summary box."""
        images = f"Images: {self.image_count}"
        if self.skipped_images:
            images += f"  ({self.skipped_images} skipped by filters)"
        lines = [
            f"Format: {self.format.label}",
            f"Destination: {self.destination}",
            images,
            f"Annotations: {self.annotation_count}",
            f"Estimated size: {human_size(self.estimated_bytes)}",
        ]
        if self.validation_errors or self.validation_warnings:
            lines.append(
                f"Validation: {self.validation_errors} error(s), "
                f"{self.validation_warnings} warning(s)"
            )
        else:
            lines.append("Validation: no issues recorded")
        if self.conflicts:
            lines.append(f"Conflicts: {len(self.conflicts)}")
            lines.extend(f"  - {text}" for text in self.conflicts[:10])
            if len(self.conflicts) > 10:
                lines.append(f"  - ... and {len(self.conflicts) - 10} more")
        return lines


@dataclass(slots=True)
class ExportResult:
    """Outcome of one export run.

    ``ok`` is True only when the run finished on its own and produced no
    per-file errors; a cancelled run reports ``ok=False`` together with the
    partial counts of what did reach the disk.
    """

    ok: bool = False
    written_files: int = 0
    copied_images: int = 0
    output_path: Path = Path()
    manifest_path: Path | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0

    def summary_line(self) -> str:
        """One-line status-bar summary."""
        head = "Export complete" if self.ok else "Export finished with problems"
        return (
            f"{head}: {self.written_files} file(s) written, "
            f"{self.copied_images} image(s) copied in {self.duration_seconds:.1f}s"
        )


# ---------------------------------------------------------------------------
# Internal planning structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PlannedImage:
    """One image resolved to its final destination paths."""

    record: ImageRecord
    source: Path
    #: Where the image file is copied to; ``None`` when referencing in place.
    destination: Path | None
    #: Name used inside the export (already sanitised and disambiguated).
    output_name: str
    #: Path written into the JSON, e.g. ``images/cat.jpg``.
    reference: str
    #: Individual annotation file for IMAGES_AND_JSON, else ``None``.
    annotation_destination: Path | None

    #: 0 for the source image, 1..n for augmented variants.
    variant_index: int = 0

    #: Annotations for this variant. ``None`` means "use the record's own",
    #: which is the case for every non-augmented entry. A geometric operation
    #: moves the boxes, so a variant must carry its own transformed copies --
    #: writing the record's originals against an augmented image is exactly
    #: the silent corruption augmentation is supposed to avoid.
    annotations: list[Any] | None = None

    #: Labels of the operations that fired, for the manifest.
    augmentation: list[str] = field(default_factory=list)

    #: The augmented pixels, held only until the file is written.
    rendered: Any = None

    @property
    def is_augmented(self) -> bool:
        return self.variant_index > 0


@dataclass(slots=True)
class _ExportPlan:
    """Everything both :meth:`preview` and :meth:`export` need to decide."""

    output_folder: Path
    images_dir: Path
    annotations_dir: Path
    planned: list[_PlannedImage] = field(default_factory=list)
    skipped: int = 0
    annotation_count: int = 0
    conflicts: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    #: ``exported name -> original name``. Keyed by the exported name because
    #: that one is unique: three images called ``cat.jpg`` would otherwise
    #: overwrite each other's entry and only the last rename would be reported.
    renames: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_output_folder(config: ExportConfig) -> Path | None:
    """Absolute, ``..``-free output folder, or ``None`` when unset."""
    folder = config.output_folder
    if folder is None or not str(folder).strip():
        return None
    candidate = Path(str(folder)).expanduser()
    try:
        return candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        return candidate.absolute()


def _split_subfolder(raw: str) -> list[str]:
    """Sanitise a configured subfolder into safe path segments.

    Accepts ``"images"`` and ``"data/images"`` alike; ``".."`` segments cannot
    survive :func:`sanitize_filename`, so the result can only point downwards.
    """
    text = (raw or "").strip().replace("\\", "/")
    segments: list[str] = []
    for part in text.split("/"):
        part = part.strip()
        if not part or part == ".":
            continue
        cleaned = sanitize_filename(part, fallback="")
        if cleaned:
            segments.append(cleaned)
    return segments


def _subfolder_path(output_folder: Path, raw: str) -> tuple[Path, str]:
    """Return ``(directory, posix_prefix)`` for a configured subfolder."""
    segments = _split_subfolder(raw)
    if not segments:
        return output_folder, ""
    directory = output_folder.joinpath(*segments)
    if not is_within(directory, output_folder):  # pragma: no cover - defensive
        return output_folder, ""
    return directory, "/".join(segments)


def _join_reference(prefix: str, name: str) -> str:
    return f"{prefix}/{name}" if prefix else name


def _claim_path(candidate: Path, claimed: set[str], claimed_paths: list[Path]) -> Path:
    """Reserve ``candidate``, disambiguating only against this run's claims.

    :func:`unique_path` also steps around files that merely *exist*, which
    would make a second export into the same folder emit ``cat_1.jpg``,
    ``cat_2.jpg`` … forever. Re-exporting must be idempotent, so collisions are
    resolved against the names claimed by this run using the same ``stem_N``
    scheme; ``unique_path`` remains the last-resort fallback.
    """
    if normalise_key(candidate) not in claimed:
        return candidate
    stem, suffix, parent = candidate.stem, candidate.suffix, candidate.parent
    for index in range(1, 10000):
        alternative = parent / f"{stem}_{index}{suffix}"
        if normalise_key(alternative) not in claimed:
            return alternative
    return unique_path(candidate, taken=claimed_paths)  # pragma: no cover - pathological


def _file_size(path: Path) -> int:
    try:
        return int(os.stat(safe_long_path(path)).st_size)
    except OSError:
        return 0


def _substitute(text: str, variables: dict[str, Any]) -> str:
    """Replace ``{{name}}`` placeholders, leaving unknown ones visible.

    Mirroring :meth:`PromptTemplate.render` keeps a typo in the export
    instruction obvious in the output instead of silently blanking it.
    """

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in variables:
            value = variables[key]
            return "" if value is None else str(value)
        return match.group(0)

    return _PLACEHOLDER_RE.sub(replace, text or "")


def _compact_json(value: Any) -> str:
    """Whitespace-free JSON, used for conversation assistant turns."""
    return json.dumps(to_jsonable(value), ensure_ascii=False, separators=(",", ":"))


def _redact(value: Any) -> Any:
    """Recursively blank anything that looks like a credential."""
    if isinstance(value, dict):
        return {
            key: ("***" if _SECRET_KEY_RE.search(str(key)) else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _report_counts(report: Any) -> tuple[int, int] | None:
    """Extract ``(errors, warnings)`` from a validation report, duck-typed.

    The validation service owns the report type; this module needs only two
    numbers from it and must keep working whichever shape it settles on.
    Returns ``None`` when the object carries no recognisable counts.
    """
    if report is None:
        return None

    def as_count(value: Any) -> int | None:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, (list, tuple, set, frozenset)):
            return len(value)
        return None

    errors = as_count(getattr(report, "error_count", None))
    warnings = as_count(getattr(report, "warning_count", None))
    if errors is None:
        errors = as_count(getattr(report, "errors", None))
    if warnings is None:
        warnings = as_count(getattr(report, "warnings", None))
    if errors is not None or warnings is not None:
        return int(errors or 0), int(warnings or 0)

    issues = getattr(report, "issues", None)
    if isinstance(issues, (list, tuple)):
        error_total = 0
        warning_total = 0
        for issue in issues:
            severity = getattr(issue, "severity", None)
            value = getattr(severity, "value", severity)
            if value == Severity.ERROR.value:
                error_total += 1
            elif value == Severity.WARNING.value:
                warning_total += 1
        return error_total, warning_total
    return None


def _dataset_counts(project: Project) -> tuple[int, int]:
    """Fall back to the per-image counters the validator leaves behind."""
    errors = sum(record.error_count for record in project.dataset.images)
    warnings = sum(record.warning_count for record in project.dataset.images)
    return errors, warnings


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class ExportService(QObject):
    """Plans and performs dataset exports.

    The service holds no project state: every call receives the project and
    configuration explicitly, so the same instance can preview one
    configuration while an async run of another is in flight (one async run at
    a time, guarded by :attr:`is_running`).
    """

    progress = pyqtSignal(int, int, str)   # done, total, message
    finished = pyqtSignal(object)          # ExportResult
    failed = pyqtSignal(str)               # actionable error message

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cancel_event = threading.Event()
        self._running = False

    # -- async control ------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """True while an async export is queued or executing."""
        return self._running

    def cancel(self) -> None:
        """Ask a running export to stop after the file in flight."""
        self._cancel_event.set()

    def run_async(
        self,
        project: Project,
        config: ExportConfig,
        *,
        validation_report: Any = None,
    ) -> bool:
        """Start an export on the global thread pool.

        Returns False (and emits :attr:`failed`) when an export is already
        running, so a double-click on Export cannot start two writers into the
        same folder.
        """
        if self._running:
            self.failed.emit(
                "An export is already running - cancel it before starting another."
            )
            return False
        self._cancel_event.clear()
        self._running = True
        try:
            QThreadPool.globalInstance().start(
                _ExportRunnable(self, project, config, validation_report)
            )
        except Exception as exc:  # noqa: BLE001 - never strand ``is_running``
            self._running = False
            logger.exception("Could not queue the export job")
            self.failed.emit(f"Could not start the export: {exc}")
            return False
        return True

    def _run_job(
        self,
        project: Project,
        config: ExportConfig,
        validation_report: Any,
    ) -> None:
        """Body of the worker thread. Never lets an exception escape."""
        try:
            result = self.export(
                project,
                config,
                progress_cb=self._emit_progress,
                cancel_check=self._cancel_event.is_set,
                validation_report=validation_report,
            )
        except Exception as exc:  # noqa: BLE001 - a worker must not kill the app
            logger.exception("Export worker failed")
            self._running = False
            self._safe_emit(self.failed, f"Export failed: {exc}")
            return
        finally:
            self._running = False
        self._safe_emit(self.finished, result)

    @staticmethod
    def _safe_emit(signal: Any, payload: Any) -> None:
        """Emit from the worker thread without ever raising back into Qt.

        An unhandled exception escaping ``QRunnable.run()`` is fatal under PyQt,
        and the service can legitimately be destroyed mid-export while the
        application shuts down, which makes ``emit`` raise ``RuntimeError``.
        """
        try:
            signal.emit(payload)
        except RuntimeError:
            logger.debug("Export result discarded: the service was destroyed")

    def _emit_progress(self, done: int, total: int, message: str) -> None:
        self.progress.emit(int(done), int(total), str(message))

    # -- preview ------------------------------------------------------------

    def preview(
        self,
        project: Project,
        config: ExportConfig,
        validation_report: Any = None,
    ) -> ExportPreview:
        """Describe the export without writing anything.

        Cheap by construction: it stats a bounded sample of images and
        serialises a bounded sample of annotation records to estimate the
        output size, rather than walking the whole dataset twice.
        """
        output_folder = _resolve_output_folder(config)
        counts = _report_counts(validation_report) or _dataset_counts(project)

        if output_folder is None:
            return ExportPreview(
                validation_errors=counts[0],
                validation_warnings=counts[1],
                destination=Path(),
                format=config.format,
                conflicts=["No output folder selected - choose a destination folder."],
            )

        plan = self._build_plan(project, config, output_folder)
        conflicts = [*plan.conflicts, *plan.errors]
        conflicts.extend(self._folder_overlap_conflicts(project, plan))

        return ExportPreview(
            image_count=len(plan.planned),
            annotation_count=plan.annotation_count,
            validation_errors=counts[0],
            validation_warnings=counts[1],
            destination=output_folder,
            format=config.format,
            estimated_bytes=self._estimate_bytes(plan, config),
            skipped_images=plan.skipped,
            conflicts=conflicts,
        )

    # -- export -------------------------------------------------------------

    def export(
        self,
        project: Project,
        config: ExportConfig,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        *,
        validation_report: Any = None,
    ) -> ExportResult:
        """Perform the export synchronously and return what happened.

        Nothing is written when the configuration is unusable or when
        ``block_on_errors`` is set and validation errors remain, so a refused
        run cannot leave a half-written dataset behind.
        """
        started = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []

        output_folder = _resolve_output_folder(config)
        if output_folder is None:
            return ExportResult(
                ok=False,
                output_path=Path(),
                errors=[
                    "No output folder selected - choose a destination folder before exporting."
                ],
                duration_seconds=time.perf_counter() - started,
            )

        error_count, _warnings = _report_counts(validation_report) or _dataset_counts(project)
        if config.block_on_errors and error_count:
            return ExportResult(
                ok=False,
                output_path=output_folder,
                errors=[
                    f"{error_count} validation error(s) still present. Fix them, or turn off "
                    f'"Block export on validation errors" in the export options.'
                ],
                duration_seconds=time.perf_counter() - started,
            )

        plan = self._build_plan(project, config, output_folder)
        errors.extend(plan.errors)
        warnings.extend(plan.conflicts)

        if not plan.planned:
            reason = (
                "the dataset is empty"
                if not project.dataset.images
                else "every image was excluded by the export filters"
            )
            return ExportResult(
                ok=False,
                output_path=output_folder,
                errors=[*errors, f"Nothing to export - {reason}."],
                warnings=warnings,
                duration_seconds=time.perf_counter() - started,
            )

        try:
            ensure_dir(output_folder)
            if config.copy_images:
                ensure_dir(plan.images_dir)
            if config.format is ExportFormat.IMAGES_AND_JSON:
                ensure_dir(plan.annotations_dir)
        except OSError as exc:
            errors.append(
                f"Cannot create the output folder {output_folder}: {exc.strerror or exc}"
            )
            return ExportResult(
                ok=False,
                output_path=output_folder,
                errors=errors,
                warnings=warnings,
                duration_seconds=time.perf_counter() - started,
            )

        written_files = 0
        copied_images = 0
        exported_images = 0
        exported_annotations = 0
        rows: list[dict[str, Any]] = []
        cancelled = False
        total = len(plan.planned)

        for index, entry in enumerate(plan.planned):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            self._report_progress(progress_cb, index, total, entry.output_name)

            if config.copy_images and entry.destination is not None:
                if entry.is_augmented:
                    if not self._write_augmented_image(entry, errors):
                        continue
                elif not self._copy_image(entry, errors):
                    continue
                copied_images += 1

            records = self._records_for(entry, config)

            if config.format is ExportFormat.IMAGES_AND_JSON:
                if entry.annotation_destination is not None:
                    try:
                        write_json_atomic(
                            entry.annotation_destination,
                            records,
                            indent=2 if config.pretty_print else None,
                        )
                    except OSError as exc:
                        errors.append(
                            f"Cannot write {entry.annotation_destination.name}: "
                            f"{exc.strerror or exc}"
                        )
                        continue
                    written_files += 1
            elif config.format is ExportFormat.VLM_CONVERSATION:
                rows.append(self._conversation_row(project, config, entry, records))
            else:
                rows.append(self._image_row(config, entry, records))

            exported_images += 1
            exported_annotations += len(records)

        self._report_progress(progress_cb, total, total, "Writing dataset files")
        written_files += self._write_dataset_files(project, config, plan, rows, errors)

        manifest_path: Path | None = None
        if config.write_manifest:
            manifest_path = self._write_manifest(
                project,
                config,
                plan,
                images=exported_images,
                annotations=exported_annotations,
                copied_images=copied_images,
                written_files=written_files,
                errors=errors,
                warnings=warnings,
            )
            if manifest_path is not None:
                written_files += 1

        if cancelled:
            warnings.append(
                f"Export cancelled after {exported_images} of {total} image(s); "
                f"the files already written were left in place."
            )
        for renamed, original in plan.renames.items():
            warnings.append(f"Renamed to avoid a collision: {original} -> {renamed}")

        duration = time.perf_counter() - started
        result = ExportResult(
            ok=not cancelled and not errors,
            written_files=written_files,
            copied_images=copied_images,
            output_path=output_folder,
            manifest_path=manifest_path,
            errors=errors,
            warnings=warnings,
            duration_seconds=duration,
        )
        logger.info(
            "Export %s: %d file(s), %d image(s) -> %s in %.2fs",
            "ok" if result.ok else "with problems",
            result.written_files,
            result.copied_images,
            output_folder,
            duration,
        )
        return result

    # -- planning -----------------------------------------------------------

    def _build_plan(
        self, project: Project, config: ExportConfig, output_folder: Path
    ) -> _ExportPlan:
        """Resolve every image to safe, unique destination paths.

        This is the security-critical half of the module: names are sanitised,
        destinations are proven to be inside ``output_folder``, in-run
        collisions are disambiguated and any attempt to write over a source
        file is refused.

        Collisions are resolved only against names claimed *by this run*, so
        re-exporting into the same folder overwrites the previous export
        instead of accumulating ``name_1``, ``name_2`` copies.
        """
        image_raw = (
            (config.conversation_image_prefix or config.images_subfolder)
            if config.format is ExportFormat.VLM_CONVERSATION
            else config.images_subfolder
        )
        images_dir, image_prefix = _subfolder_path(output_folder, image_raw)
        annotations_dir, _ = _subfolder_path(output_folder, config.annotations_subfolder)

        plan = _ExportPlan(
            output_folder=output_folder,
            images_dir=images_dir,
            annotations_dir=annotations_dir,
        )

        claimed_images: set[str] = set()
        claimed_image_paths: list[Path] = []
        claimed_annotations: set[str] = set()
        claimed_annotation_paths: list[Path] = []

        # Every file the dataset was read from, not merely the one belonging to
        # the record being planned: exporting into a source folder can otherwise
        # aim record B's copy at record A's original.
        source_image_keys = {
            normalise_key(record.file_path) for record in project.dataset.images
        }
        source_annotation_keys = {
            normalise_key(record.source_annotation_path)
            for record in project.dataset.images
            if record.source_annotation_path is not None
        }

        for position, record in enumerate(project.dataset.images):
            if config.skip_unannotated and not record.is_annotated:
                plan.skipped += 1
                continue
            if config.only_reviewed and record.review_state not in _REVIEWED_STATES:
                plan.skipped += 1
                continue

            source = Path(record.file_path)
            safe_name = sanitize_filename(record.file_name, fallback=f"image_{position + 1}")
            destination: Path | None = None
            output_name = safe_name

            if config.copy_images:
                candidate = images_dir / safe_name
                if not is_within(candidate, output_folder):
                    plan.errors.append(
                        f"Refusing to write outside the output folder: {record.file_name}"
                    )
                    plan.skipped += 1
                    continue
                claimed_candidate = _claim_path(candidate, claimed_images, claimed_image_paths)
                candidate_key = normalise_key(claimed_candidate)
                if candidate_key in source_image_keys:
                    plan.errors.append(
                        f"Refusing to overwrite the source image {claimed_candidate} - choose "
                        f"an output folder outside the image folder, or turn off 'Copy images'."
                    )
                    # Claimed even though nothing is written there: leaving the
                    # path free would let the next same-named image take this
                    # destination and clobber the source just protected.
                    claimed_images.add(candidate_key)
                    claimed_image_paths.append(claimed_candidate)
                    plan.skipped += 1
                    continue
                if claimed_candidate != candidate:
                    plan.renames[claimed_candidate.name] = safe_name
                    plan.conflicts.append(
                        f"Duplicate output name '{safe_name}' ({source}) exported as "
                        f"'{claimed_candidate.name}'"
                    )
                candidate = claimed_candidate
                destination = candidate
                output_name = candidate.name
                claimed_images.add(candidate_key)
                claimed_image_paths.append(candidate)
                reference = _join_reference(image_prefix, output_name)
            else:
                reference = relative_or_absolute(source, output_folder).replace("\\", "/")

            annotation_destination: Path | None = None
            if config.format is ExportFormat.IMAGES_AND_JSON:
                annotation_destination = self._plan_annotation_path(
                    project,
                    plan,
                    output_name=output_name,
                    position=position,
                    source_annotations=source_annotation_keys,
                    claimed=claimed_annotations,
                    claimed_paths=claimed_annotation_paths,
                )

            plan.planned.append(
                _PlannedImage(
                    record=record,
                    source=source,
                    destination=destination,
                    output_name=output_name,
                    reference=reference,
                    annotation_destination=annotation_destination,
                )
            )
            plan.annotation_count += record.annotation_count

        if self._augmentation_active(project, config):
            self._expand_with_variants(project, config, plan)

        return plan

    # ------------------------------------------------------------------
    # Augmentation
    # ------------------------------------------------------------------

    @staticmethod
    def _augmentation_active(project: Project, config: ExportConfig) -> bool:
        """Whether this run should produce augmented copies.

        Requires both the export flag and a pipeline with enabled operations,
        and only makes sense when image files are actually being written --
        an "annotations only" export has nothing to augment.
        """
        if not getattr(config, "augment_on_export", False):
            return False
        if not config.copy_images:
            return False
        pipeline = getattr(project, "augmentation", None)
        return bool(pipeline is not None and pipeline.is_active)

    def _expand_with_variants(
        self, project: Project, config: ExportConfig, plan: _ExportPlan
    ) -> None:
        """Add augmented variants to the plan, alongside the originals.

        Each variant carries the pixels *and* the annotations produced from the
        same transform, so a geometric operation can never leave the boxes
        describing the original image. Failures are reported per image and the
        original still exports.
        """
        from app.services.augmentation_service import AugmentationService
        from app.utils.image_utils import load_image

        pipeline = project.augmentation
        service = AugmentationService(pipeline)
        originals = list(plan.planned)
        expanded: list[_PlannedImage] = []
        claimed = {entry.output_name for entry in originals}

        for entry in originals:
            if pipeline.keep_original:
                expanded.append(entry)

            try:
                image = load_image(entry.source, mode="RGB")
            except (OSError, ValueError) as exc:
                plan.errors.append(
                    f"Cannot augment {entry.record.file_name}: {exc}"
                )
                if not pipeline.keep_original:
                    expanded.append(entry)
                continue

            # Seed from the image id so a re-run reproduces the same dataset.
            seed = pipeline.seed
            if seed is not None:
                seed = seed + (abs(hash(entry.record.id)) % 100_000)

            try:
                variants = service.variants(
                    image, entry.record.annotations, seed=seed
                )
            except Exception as exc:  # noqa: BLE001 - one image must not stop the run
                logger.warning("augmentation failed for %s: %s", entry.source, exc)
                plan.errors.append(
                    f"Augmentation failed for {entry.record.file_name}: {exc}"
                )
                if not pipeline.keep_original:
                    expanded.append(entry)
                continue

            stem = Path(entry.output_name).stem
            suffix = Path(entry.output_name).suffix or ".jpg"

            for result in variants:
                if result.is_original:
                    continue  # already added above when keep_original is set
                name = f"{pipeline.variant_name(stem, result.variant_index)}{suffix}"
                name = self._unique_name(name, claimed)
                claimed.add(name)

                destination = plan.images_dir / name if entry.destination else None
                annotation_destination = (
                    entry.annotation_destination.with_name(f"{Path(name).stem}.json")
                    if entry.annotation_destination is not None
                    else None
                )
                reference = (
                    f"{config.images_subfolder}/{name}"
                    if config.images_subfolder
                    else name
                )

                expanded.append(
                    _PlannedImage(
                        record=entry.record,
                        source=entry.source,
                        destination=destination,
                        output_name=name,
                        reference=reference,
                        annotation_destination=annotation_destination,
                        variant_index=result.variant_index,
                        annotations=result.annotations,
                        augmentation=list(result.applied),
                        rendered=result.image,
                    )
                )
                plan.annotation_count += len(result.annotations)

        plan.planned = expanded

    @staticmethod
    def _unique_name(name: str, claimed: set[str]) -> str:
        """Disambiguate against names already promised to another entry."""
        if name not in claimed:
            return name
        stem, suffix = Path(name).stem, Path(name).suffix
        for index in range(1, 10_000):
            candidate = f"{stem}_{index}{suffix}"
            if candidate not in claimed:
                return candidate
        return name

    @staticmethod
    def _plan_annotation_path(
        project: Project,
        plan: _ExportPlan,
        *,
        output_name: str,
        position: int,
        source_annotations: set[str],
        claimed: set[str],
        claimed_paths: list[Path],
    ) -> Path | None:
        """Destination of one per-image annotation file, or ``None`` if refused.

        Refuses to write over any JSON the dataset's annotations were imported
        from - not just this record's - unless the project explicitly allows
        source overwriting.
        """
        stem = sanitize_filename(Path(output_name).stem, fallback=f"image_{position + 1}")
        candidate = plan.annotations_dir / f"{stem}.json"
        if not is_within(candidate, plan.output_folder):
            plan.errors.append(
                f"Refusing to write annotations outside the output folder: {stem}.json"
            )
            return None
        renamed = _claim_path(candidate, claimed, claimed_paths)
        renamed_key = normalise_key(renamed)
        if renamed_key in source_annotations:
            if project.allow_source_overwrite:
                plan.conflicts.append(
                    f"Overwriting the source annotation file {renamed} "
                    f"(allowed by the project setting)"
                )
            else:
                plan.errors.append(
                    f"Refusing to overwrite the source annotation file {renamed} - "
                    f"choose a different output folder."
                )
                # Claimed anyway, for the reason given in _build_plan.
                claimed.add(renamed_key)
                claimed_paths.append(renamed)
                return None
        if renamed != candidate:
            plan.renames[renamed.name] = candidate.name
            plan.conflicts.append(
                f"Duplicate annotation file '{candidate.name}' exported as '{renamed.name}'"
            )
        claimed.add(renamed_key)
        claimed_paths.append(renamed)
        return renamed

    @staticmethod
    def _folder_overlap_conflicts(project: Project, plan: _ExportPlan) -> list[str]:
        """Warn when the export writes into (or under) a dataset source folder."""
        messages: list[str] = []
        seen: set[str] = set()
        for folder in project.source_folders:
            source_dir = Path(folder.path)
            text: str | None = None
            if same_path(source_dir, plan.output_folder) or same_path(
                source_dir, plan.images_dir
            ):
                text = (
                    f"The output folder is also a source folder ({source_dir}); exported files "
                    f"would land next to the originals."
                )
            elif is_within(plan.output_folder, source_dir):
                text = (
                    f"The output folder lies inside the source folder {source_dir}; a re-scan "
                    f"would import the exported copies."
                )
            if text and text not in seen:
                seen.add(text)
                messages.append(text)
        return messages

    @staticmethod
    def _estimate_bytes(plan: _ExportPlan, config: ExportConfig) -> int:
        """Approximate output size from bounded samples of images and records."""
        count = len(plan.planned)
        if not count:
            return 0

        image_bytes = 0
        if config.copy_images:
            sample = plan.planned[:_ESTIMATE_SAMPLE]
            sampled = sum(_file_size(entry.source) for entry in sample)
            image_bytes = int(sampled / len(sample) * count) if sample else 0

        json_sample = plan.planned[:_ESTIMATE_SAMPLE]
        serialized = 0
        for entry in json_sample:
            records = entry.record.to_annotation_records(
                include_metadata=config.include_provenance,
                bbox_as_int=config.integer_bbox,
            )
            serialized += len(_compact_json(records)) + len(entry.reference) + 64
        json_bytes = int(serialized / len(json_sample) * count) if json_sample else 0
        if config.pretty_print and config.format is not ExportFormat.JSONL:
            json_bytes = int(json_bytes * 1.4)
        return image_bytes + json_bytes

    # -- writing ------------------------------------------------------------

    @staticmethod
    def _report_progress(
        progress_cb: ProgressCallback | None, done: int, total: int, message: str
    ) -> None:
        """Call the progress callback without letting it abort the export."""
        if progress_cb is None:
            return
        try:
            progress_cb(done, total, message)
        except Exception:  # noqa: BLE001 - the caller's UI must not break the writer
            logger.debug("Export progress callback raised", exc_info=True)

    def _records_for(
        self, entry: _PlannedImage, config: ExportConfig
    ) -> list[dict[str, Any]]:
        """Annotation records for one planned entry.

        An augmented variant carries its own transformed annotations; every
        other entry uses the record's.
        """
        if entry.annotations is not None:
            return [
                annotation.to_record(
                    include_metadata=config.include_provenance,
                    bbox_as_int=config.integer_bbox,
                )
                for annotation in entry.annotations
            ]
        return entry.record.to_annotation_records(
            include_metadata=config.include_provenance,
            bbox_as_int=config.integer_bbox,
        )

    def _write_augmented_image(
        self, entry: _PlannedImage, errors: list[str]
    ) -> bool:
        """Render and save one augmented variant.

        The pixels were produced together with ``entry.annotations``, so the
        two cannot drift apart.
        """
        if entry.destination is None or entry.rendered is None:
            return False
        try:
            ensure_dir(entry.destination.parent)
            image = entry.rendered
            if entry.destination.suffix.lower() in (".jpg", ".jpeg"):
                image.convert("RGB").save(
                    safe_long_path(entry.destination), quality=92, optimize=True
                )
            else:
                image.save(safe_long_path(entry.destination))
            # Release the pixels as soon as they are on disk: a large export
            # would otherwise hold every variant in memory at once.
            entry.rendered = None
            return True
        except (OSError, ValueError) as exc:
            errors.append(
                f"Cannot write the augmented image {entry.output_name}: {exc}"
            )
            return False

    @staticmethod
    def _copy_image(entry: _PlannedImage, errors: list[str]) -> bool:
        """Copy one image, reporting rather than raising on failure.

        A failed copy drops the image from the export entirely: a manifest
        pointing at a file that is not there is worse than a reported error.
        """
        if entry.destination is None:  # pragma: no cover - guarded by the caller
            return False
        try:
            shutil.copy2(safe_long_path(entry.source), safe_long_path(entry.destination))
            return True
        except FileNotFoundError:
            errors.append(f"Source image is missing, skipped: {entry.source}")
        except PermissionError as exc:
            errors.append(
                f"Permission denied copying {entry.source.name}: {exc.strerror or exc}. "
                f"Is the file open in another application?"
            )
        except OSError as exc:
            errors.append(f"Could not copy {entry.source.name}: {exc.strerror or exc}")
        return False

    @staticmethod
    def _image_row(
        config: ExportConfig, entry: _PlannedImage, records: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Per-image entry shared by the MANIFEST and JSONL layouts."""
        record = entry.record
        metadata: dict[str, Any] = dict(record.metadata)
        if config.include_provenance:
            metadata["review_state"] = record.review_state.value
        return {
            "file": entry.reference,
            "width": record.width,
            "height": record.height,
            "annotations": records,
            "metadata": metadata,
            "tags": list(record.tags),
        }

    @staticmethod
    def _conversation_row(
        project: Project,
        config: ExportConfig,
        entry: _PlannedImage,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """One VLM fine-tuning sample (image plus human/assistant turns)."""
        variables: dict[str, Any] = {
            "filename": entry.output_name,
            "image_width": entry.record.width,
            "image_height": entry.record.height,
            "schema": project.schema_def.describe_for_prompt(),
        }
        turns: list[dict[str, str]] = []
        system_prompt = (config.conversation_system_prompt or "").strip()
        if system_prompt:
            turns.append({"from": "system", "value": _substitute(system_prompt, variables)})
        turns.append(
            {
                "from": config.conversation_human_role,
                "value": _substitute(config.conversation_instruction, variables),
            }
        )
        turns.append(
            {
                "from": config.conversation_assistant_role,
                "value": _compact_json({"objects": records}),
            }
        )
        return {"image": entry.reference, "conversations": turns}

    @staticmethod
    def _write_dataset_files(
        project: Project,
        config: ExportConfig,
        plan: _ExportPlan,
        rows: list[dict[str, Any]],
        errors: list[str],
    ) -> int:
        """Write the combined dataset file for the aggregate formats."""
        if config.format is ExportFormat.IMAGES_AND_JSON or not rows:
            return 0
        try:
            if config.format is ExportFormat.MANIFEST:
                write_json_atomic(
                    plan.output_folder / DATASET_JSON_NAME,
                    {
                        "schema": project.schema_def.model_dump(mode="json"),
                        "images": rows,
                    },
                    indent=2 if config.pretty_print else None,
                )
            else:
                write_jsonl_atomic(plan.output_folder / DATASET_JSONL_NAME, rows)
        except OSError as exc:
            errors.append(f"Cannot write the dataset file: {exc.strerror or exc}")
            return 0
        return 1

    @staticmethod
    def _write_manifest(
        project: Project,
        config: ExportConfig,
        plan: _ExportPlan,
        *,
        images: int,
        annotations: int,
        copied_images: int,
        written_files: int,
        errors: list[str],
        warnings: list[str],
    ) -> Path | None:
        """Write ``dataset_manifest.json`` describing the run.

        The configuration is redacted before it is written: the manifest is
        meant to travel with the dataset, and nothing that looks like a
        credential may travel with it.
        """
        payload: dict[str, Any] = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "application": {"name": APP_NAME, "version": APP_VERSION},
            "format": config.format.value,
            "format_label": config.format.label,
            "schema_version": project.schema_def.version,
            "schema_name": project.schema_def.name,
            "project": {
                "id": project.id,
                "name": project.name,
                "file": str(project.file_path) if project.file_path is not None else None,
            },
            "image_count": images,
            "annotation_count": annotations,
            "copied_images": copied_images,
            "files_written": written_files,
            "skipped_images": plan.skipped,
            "renamed_files": [
                {"original": original, "exported": exported}
                for exported, original in plan.renames.items()
            ],
            "errors": list(errors),
            "warnings": list(warnings),
            "export_config": _redact(config.model_dump(mode="json")),
        }
        target = plan.output_folder / MANIFEST_FILE_NAME
        try:
            write_json_atomic(target, payload, indent=2)
        except OSError as exc:
            errors.append(f"Cannot write {MANIFEST_FILE_NAME}: {exc.strerror or exc}")
            return None
        return target


class _ExportRunnable(QRunnable):
    """Thread-pool wrapper so a long export never blocks the GUI thread."""

    def __init__(
        self,
        service: ExportService,
        project: Project,
        config: ExportConfig,
        validation_report: Any,
    ) -> None:
        super().__init__()
        self._service = service
        self._project = project
        self._config = config
        self._validation_report = validation_report

    def run(self) -> None:
        """QRunnable entry point; delegates to the service's guarded job body."""
        self._service._run_job(self._project, self._config, self._validation_report)
