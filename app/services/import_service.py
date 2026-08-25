"""Importing images, folders and existing datasets.

Spec sections 7, 8, 60 and 61.

Two behaviours matter more than anything else here:

* **A missing annotation file is not an error.** The image is imported and
  marked unannotated. Nothing raises, nothing aborts the batch.
* **Nothing is discarded.** Unknown keys are collected and offered to the user
  as candidate schema fields, but they survive on the annotation either way.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from app.constants import (
    ENUM_INFERENCE_MAX_CARDINALITY,
    SUPPORTED_ANNOTATION_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    Severity,
)
from app.models.annotation import Annotation
from app.models.dataset import Dataset, ImageRecord
from app.models.schema import (
    DatasetSchema,
    FieldDefinition,
    infer_field_type,
    is_valid_field_name,
)
from app.utils.image_utils import probe_image, sha256_file
from app.utils.json_utils import JsonError, read_json_safe, read_jsonl
from app.utils.logging import get_logger
from app.utils.paths import is_image_file, iter_image_files, natural_sort_key, normalise_key

logger = get_logger(__name__)

__all__ = [
    "ImportOptions",
    "ImportIssue",
    "ImportResult",
    "ImportService",
    "discover_unknown_fields",
    "build_field_definitions",
]

#: Keys a manifest entry may use to point at its image.
_IMAGE_KEYS = ("file", "image", "path", "file_name", "filename", "image_path", "img")

#: Keys a manifest entry may use to hold its annotation list.
_ANNOTATION_KEYS = ("annotations", "objects", "boxes", "labels", "regions")

#: How many example values to keep per unknown field.
_SAMPLE_LIMIT = 20


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ImportOptions:
    """User choices from the import dialog."""

    recursive: bool = True
    pair_json: bool = True
    compute_hashes: bool = False
    skip_duplicates: bool = True
    annotation_suffixes: tuple[str, ...] = (".json",)


@dataclass(slots=True)
class ImportIssue:
    """One problem encountered while importing, never fatal on its own."""

    path: Path
    message: str
    severity: Severity = Severity.WARNING

    def render(self) -> str:
        return f"{self.severity.label}: {self.path.name} — {self.message}"


@dataclass
class ImportResult:
    """Everything an import produced, including what went wrong."""

    records: list[ImageRecord] = field(default_factory=list)
    issues: list[ImportIssue] = field(default_factory=list)
    unknown_fields: dict[str, list[Any]] = field(default_factory=dict)
    annotated_count: int = 0
    unannotated_count: int = 0
    skipped_duplicates: int = 0
    scanned_files: int = 0
    cancelled: bool = False

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity is Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity is Severity.WARNING)

    @property
    def total_annotations(self) -> int:
        return sum(record.annotation_count for record in self.records)

    def summary(self) -> str:
        parts = [f"{len(self.records):,} image" + ("" if len(self.records) == 1 else "s")]
        if self.annotated_count:
            parts.append(f"{self.annotated_count:,} annotated")
        if self.unannotated_count:
            parts.append(f"{self.unannotated_count:,} unannotated")
        if self.skipped_duplicates:
            parts.append(f"{self.skipped_duplicates:,} already in project")
        if self.error_count:
            parts.append(f"{self.error_count:,} error(s)")
        if self.warning_count:
            parts.append(f"{self.warning_count:,} warning(s)")
        return " · ".join(parts)


# ---------------------------------------------------------------------------
# Unknown-field discovery (spec 60/61)
# ---------------------------------------------------------------------------


def discover_unknown_fields(
    records: Iterable[dict[str, Any]], schema: DatasetSchema
) -> dict[str, list[Any]]:
    """Collect keys present in ``records`` but absent from ``schema``.

    Returns a mapping of field name to a bounded list of sample values, which
    the import dialog uses both to infer a type and to show the user what the
    field actually contains.
    """
    known = set(schema.field_names)
    found: dict[str, list[Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        for key, value in record.items():
            if key in known or not is_valid_field_name(key):
                continue
            samples = found.setdefault(key, [])
            if len(samples) < _SAMPLE_LIMIT:
                samples.append(value)
    return found


def build_field_definitions(unknown: dict[str, list[Any]]) -> list[FieldDefinition]:
    """Turn discovered fields into schema definitions with inferred types."""
    definitions: list[FieldDefinition] = []
    for name, samples in unknown.items():
        if not is_valid_field_name(name):
            continue
        field_type, options = infer_field_type(samples, key=name)
        try:
            definition = FieldDefinition(name=name, type=field_type, options=options)
        except ValueError:  # pragma: no cover - guarded by is_valid_field_name
            continue
        if field_type.value == "object":
            nested = [
                inner
                for value in samples
                if isinstance(value, dict)
                for inner in value.values()
            ]
            if nested:
                definition.value_type = infer_field_type(nested)[0]
        definitions.append(definition)
    return definitions


# ---------------------------------------------------------------------------
# Worker plumbing
# ---------------------------------------------------------------------------

ProgressCallback = Callable[[int, int, str], None]


class _ImportRunnable(QRunnable):
    """Runs an import callable off the GUI thread."""

    def __init__(self, service: "ImportService", work: Callable[[], ImportResult]) -> None:
        super().__init__()
        self._service = service
        self._work = work
        self.setAutoDelete(True)

    def run(self) -> None:  # pragma: no cover - exercised via run_async
        try:
            result = self._work()
        except Exception as exc:  # noqa: BLE001 - a worker must never crash the pool
            logger.error("import failed", exc_info=exc)
            self._service.failed.emit(str(exc))
            return
        finally:
            self._service._running = False
        self._service.finished.emit(result)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class ImportService(QObject):
    """Scans the filesystem and builds :class:`ImageRecord` objects.

    Every public entry point is also callable synchronously so the logic can be
    unit-tested without a running event loop; :meth:`run_async` wraps one in a
    worker and reports through signals.
    """

    progress = pyqtSignal(int, int, str)   # done, total, current file
    finished = pyqtSignal(object)          # ImportResult
    failed = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cancel = threading.Event()
        self._running = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)

    # ------------------------------------------------------------------
    # Async control
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    def cancel(self) -> None:
        self._cancel.set()

    def run_async(self, work: Callable[[], ImportResult]) -> bool:
        """Queue ``work`` on the pool. Returns False if one is already running."""
        if self._running:
            return False
        self._cancel.clear()
        self._running = True
        self._pool.start(_ImportRunnable(self, work))
        return True

    def wait(self, timeout_ms: int = 30_000) -> bool:
        return self._pool.waitForDone(timeout_ms)

    def _cancelled(self) -> bool:
        return self._cancel.is_set()

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def scan_folder(self, folder: Path | str, options: ImportOptions) -> list[Path]:
        """Every supported image under ``folder``, natural-sorted."""
        return list(iter_image_files(Path(folder), recursive=options.recursive))

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    def import_paths(
        self,
        paths: Sequence[Path | str],
        options: ImportOptions | None = None,
        existing: Dataset | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> ImportResult:
        """Import a mixed list of images, folders and JSON files.

        This is what drag-and-drop calls: it sorts the input by kind and does
        the right thing with each.
        """
        options = options or ImportOptions()
        result = ImportResult()

        image_paths: list[Path] = []
        manifests: list[Path] = []

        for raw in paths:
            path = Path(raw)
            try:
                if path.is_dir():
                    image_paths.extend(self.scan_folder(path, options))
                elif is_image_file(path):
                    image_paths.append(path)
                elif path.suffix.lower() in SUPPORTED_ANNOTATION_EXTENSIONS:
                    manifests.append(path)
                else:
                    result.issues.append(
                        ImportIssue(path, "unsupported file type", Severity.INFO)
                    )
            except OSError as exc:
                result.issues.append(
                    ImportIssue(path, f"cannot access: {exc.strerror or exc}", Severity.ERROR)
                )

        if image_paths:
            self._ingest_images(image_paths, options, existing, result, progress_cb)

        for manifest in manifests:
            if self._cancelled():
                break
            partial = self.import_manifest(manifest, options, existing, progress_cb=progress_cb)
            self._merge(result, partial)

        result.cancelled = self._cancelled()
        return result

    def import_folder(
        self,
        folder: Path | str,
        options: ImportOptions | None = None,
        existing: Dataset | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> ImportResult:
        options = options or ImportOptions()
        result = ImportResult()
        paths = self.scan_folder(folder, options)
        self._ingest_images(paths, options, existing, result, progress_cb)
        result.cancelled = self._cancelled()
        return result

    def import_images(
        self,
        paths: Sequence[Path | str],
        options: ImportOptions | None = None,
        existing: Dataset | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> ImportResult:
        options = options or ImportOptions()
        result = ImportResult()
        self._ingest_images([Path(p) for p in paths], options, existing, result, progress_cb)
        result.cancelled = self._cancelled()
        return result

    # ------------------------------------------------------------------
    # Image ingestion + JSON pairing
    # ------------------------------------------------------------------

    def _ingest_images(
        self,
        paths: Sequence[Path],
        options: ImportOptions,
        existing: Dataset | None,
        result: ImportResult,
        progress_cb: ProgressCallback | None,
    ) -> None:
        ordered = sorted(paths, key=lambda p: natural_sort_key(p.name))
        total = len(ordered)
        result.scanned_files += total

        seen: set[str] = {
            normalise_key(record.file_path) for record in (existing.images if existing else [])
        }
        raw_records: list[dict[str, Any]] = []

        for index, path in enumerate(ordered, start=1):
            if self._cancelled():
                break
            self._report(progress_cb, index, total, path.name)

            key = normalise_key(path)
            if options.skip_duplicates and key in seen:
                result.skipped_duplicates += 1
                continue
            seen.add(key)

            record = self._build_record(path, options, result)
            if options.pair_json:
                sidecar = self._find_sidecar(path, options)
                if sidecar is not None:
                    raw_records.extend(self._attach_annotations(record, sidecar, result))

            if options.compute_hashes:
                record.sha256 = sha256_file(path)

            record.dirty = False
            result.records.append(record)
            if record.is_annotated:
                result.annotated_count += 1
            else:
                result.unannotated_count += 1

        if raw_records:
            result.unknown_fields = _merge_samples(
                result.unknown_fields, _collect_keys(raw_records)
            )

    def _build_record(
        self, path: Path, options: ImportOptions, result: ImportResult
    ) -> ImageRecord:
        info = probe_image(path)
        record = ImageRecord(file_path=path, width=info.width, height=info.height)
        if not info.ok:
            record.load_error = info.error or "image could not be read"
            result.issues.append(
                ImportIssue(path, record.load_error, Severity.ERROR)
            )
        return record

    def _find_sidecar(self, image_path: Path, options: ImportOptions) -> Path | None:
        """Locate ``<stem>.json`` beside the image, or in an ``annotations`` folder.

        A miss is completely normal: the image simply imports unannotated.
        """
        folder = image_path.parent
        for suffix in options.annotation_suffixes:
            candidates = (
                folder / f"{image_path.stem}{suffix}",
                folder / "annotations" / f"{image_path.stem}{suffix}",
                folder.parent / "annotations" / f"{image_path.stem}{suffix}",
            )
            for candidate in candidates:
                try:
                    if candidate.is_file():
                        return candidate
                except OSError:
                    continue
        return None

    def _attach_annotations(
        self, record: ImageRecord, sidecar: Path, result: ImportResult
    ) -> list[dict[str, Any]]:
        """Load a sidecar file onto ``record``; returns its raw records."""
        data, error = read_json_safe(sidecar)
        if error is not None:
            result.issues.append(ImportIssue(sidecar, error, Severity.ERROR))
            return []

        raw = _extract_annotation_list(data)
        if raw is None:
            result.issues.append(
                ImportIssue(
                    sidecar,
                    "file does not contain an annotation array or object",
                    Severity.WARNING,
                )
            )
            return []

        warnings = record.load_annotation_records(raw)
        for warning in warnings:
            result.issues.append(ImportIssue(sidecar, warning, Severity.WARNING))
        record.source_annotation_path = sidecar
        return [item for item in raw if isinstance(item, dict)]

    # ------------------------------------------------------------------
    # Manifests
    # ------------------------------------------------------------------

    def import_manifest(
        self,
        json_path: Path | str,
        options: ImportOptions | None = None,
        existing: Dataset | None = None,
        base_dir: Path | str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> ImportResult:
        """Import a dataset described by one JSON or JSONL document.

        The shape is sniffed rather than configured, because real datasets use
        at least six different conventions and asking the user to identify
        theirs is a poor trade.
        """
        options = options or ImportOptions()
        path = Path(json_path)
        result = ImportResult()
        roots = [Path(base_dir)] if base_dir else []
        roots.extend([path.parent, path.parent / "images", path.parent.parent])

        entries: list[tuple[Any, list[Any]]] = []

        if path.suffix.lower() == ".jsonl":
            for line_number, value, error in read_jsonl(path):
                if error is not None:
                    result.issues.append(
                        ImportIssue(path, f"line {line_number}: {error}", Severity.WARNING)
                    )
                    continue
                parsed = _parse_manifest_entry(value)
                if parsed is not None:
                    entries.append(parsed)
        else:
            data, error = read_json_safe(path)
            if error is not None:
                result.issues.append(ImportIssue(path, error, Severity.ERROR))
                return result
            entries = _parse_manifest(data, result, path)

        if not entries:
            result.issues.append(
                ImportIssue(path, "no image records found in this file", Severity.ERROR)
            )
            return result

        seen: set[str] = {
            normalise_key(record.file_path) for record in (existing.images if existing else [])
        }
        raw_records: list[dict[str, Any]] = []
        total = len(entries)

        for index, (reference, annotations) in enumerate(entries, start=1):
            if self._cancelled():
                break
            name = str(reference)
            self._report(progress_cb, index, total, name)

            resolved = _resolve_image(reference, roots)
            if resolved is None:
                result.issues.append(
                    ImportIssue(
                        Path(name), "image referenced by the manifest was not found", Severity.ERROR
                    )
                )
                continue

            key = normalise_key(resolved)
            if options.skip_duplicates and key in seen:
                result.skipped_duplicates += 1
                continue
            seen.add(key)

            record = self._build_record(resolved, options, result)
            dict_records = [item for item in annotations if isinstance(item, dict)]
            if dict_records:
                for warning in record.load_annotation_records(dict_records):
                    result.issues.append(ImportIssue(path, warning, Severity.WARNING))
                record.source_annotation_path = path
                raw_records.extend(dict_records)

            if options.compute_hashes:
                record.sha256 = sha256_file(resolved)

            record.dirty = False
            result.records.append(record)
            if record.is_annotated:
                result.annotated_count += 1
            else:
                result.unannotated_count += 1

        result.scanned_files += total
        if raw_records:
            result.unknown_fields = _merge_samples(
                result.unknown_fields, _collect_keys(raw_records)
            )
        result.cancelled = self._cancelled()
        return result

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _report(
        self, progress_cb: ProgressCallback | None, done: int, total: int, name: str
    ) -> None:
        if progress_cb is not None:
            progress_cb(done, total, name)
        self.progress.emit(done, total, name)

    @staticmethod
    def _merge(target: ImportResult, other: ImportResult) -> None:
        target.records.extend(other.records)
        target.issues.extend(other.issues)
        target.unknown_fields = _merge_samples(target.unknown_fields, other.unknown_fields)
        target.annotated_count += other.annotated_count
        target.unannotated_count += other.unannotated_count
        target.skipped_duplicates += other.skipped_duplicates
        target.scanned_files += other.scanned_files


# ---------------------------------------------------------------------------
# Manifest shape sniffing
# ---------------------------------------------------------------------------


def _parse_manifest(
    data: Any, result: ImportResult, path: Path
) -> list[tuple[Any, list[Any]]]:
    """Normalise any supported manifest shape into ``[(image_ref, records)]``."""
    entries: list[tuple[Any, list[Any]]] = []

    # {"images": [...]} or {"data": [...]}
    if isinstance(data, dict):
        for container_key in ("images", "data", "records", "items", "samples"):
            container = data.get(container_key)
            if isinstance(container, list):
                for value in container:
                    parsed = _parse_manifest_entry(value)
                    if parsed is not None:
                        entries.append(parsed)
                return entries

        # {"image001.jpg": [ {...} ], ...} - a filename-keyed map
        if data and all(isinstance(v, list) for v in data.values()):
            return [(key, value) for key, value in data.items()]

        # A single per-image record
        parsed = _parse_manifest_entry(data)
        if parsed is not None:
            return [parsed]

    elif isinstance(data, list):
        for value in data:
            parsed = _parse_manifest_entry(value)
            if parsed is not None:
                entries.append(parsed)
        if entries:
            return entries
        # A bare annotation array cannot name its own image.
        if data and all(isinstance(v, dict) for v in data):
            result.issues.append(
                ImportIssue(
                    path,
                    "this file is a bare annotation array with no image reference; "
                    "import it as a sidecar next to its image instead",
                    Severity.ERROR,
                )
            )
    return entries


def _parse_manifest_entry(value: Any) -> tuple[Any, list[Any]] | None:
    """Extract ``(image_reference, annotation_records)`` from one entry."""
    if not isinstance(value, dict):
        return None

    reference: Any = None
    for key in _IMAGE_KEYS:
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate:
            reference = candidate
            break
    if reference is None:
        return None

    for key in _ANNOTATION_KEYS:
        candidate = value.get(key)
        if isinstance(candidate, list):
            return reference, candidate

    # VLM conversation format: the assistant turn may carry the JSON payload.
    conversations = value.get("conversations")
    if isinstance(conversations, list):
        return reference, _annotations_from_conversation(conversations)

    return reference, []


def _annotations_from_conversation(conversations: list[Any]) -> list[Any]:
    """Pull an ``{"objects": [...]}`` payload out of an assistant turn."""
    from app.utils.json_utils import extract_json_object

    for turn in reversed(conversations):
        if not isinstance(turn, dict):
            continue
        if str(turn.get("from", "")).lower() in ("human", "user", "system"):
            continue
        text = turn.get("value") or turn.get("content")
        if not isinstance(text, str):
            continue
        try:
            payload = extract_json_object(text)
        except JsonError:
            continue
        if isinstance(payload, dict):
            for key in _ANNOTATION_KEYS:
                if isinstance(payload.get(key), list):
                    return payload[key]
        elif isinstance(payload, list):
            return payload
    return []


def _extract_annotation_list(data: Any) -> list[Any] | None:
    """Normalise a sidecar file's contents into a list of records."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in _ANNOTATION_KEYS:
            if isinstance(data.get(key), list):
                return data[key]
        # A single record object is a legal sidecar.
        if any(key in data for key in ("bbox", "label")):
            return [data]
    return None


def _resolve_image(reference: Any, roots: Sequence[Path]) -> Path | None:
    """Find the image a manifest entry points at, trying each root in turn."""
    text = str(reference).strip().replace("\\", "/")
    if not text:
        return None
    candidate = Path(text)
    try:
        if candidate.is_absolute() and candidate.is_file():
            return candidate
    except OSError:
        return None

    for root in roots:
        for attempt in (root / text, root / candidate.name):
            try:
                if attempt.is_file():
                    return attempt
            except OSError:
                continue
    return None


def _collect_keys(records: Sequence[dict[str, Any]]) -> dict[str, list[Any]]:
    """Every non-reserved key with bounded sample values."""
    found: dict[str, list[Any]] = {}
    for record in records:
        for key, value in record.items():
            if not is_valid_field_name(key):
                continue
            samples = found.setdefault(key, [])
            if len(samples) < _SAMPLE_LIMIT:
                samples.append(value)
    return found


def _merge_samples(
    target: dict[str, list[Any]], other: dict[str, list[Any]]
) -> dict[str, list[Any]]:
    merged = {key: list(values) for key, values in target.items()}
    for key, values in other.items():
        existing = merged.setdefault(key, [])
        for value in values:
            if len(existing) >= _SAMPLE_LIMIT:
                break
            existing.append(value)
    return merged
