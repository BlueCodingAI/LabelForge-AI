"""Dataset validation.

Spec section 24. Every check produces a stable machine ``code`` alongside a
sentence a human can act on, and every issue carries enough location
information for the panel to navigate straight to the offending object.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from app.constants import RESERVED_ANNOTATION_KEYS, FieldType, Severity
from app.models.annotation import Annotation
from app.models.dataset import ImageRecord
from app.models.project import Project
from app.models.schema import DatasetSchema, FieldDefinition
from app.utils.image_utils import probe_image
from app.utils.logging import get_logger
from app.utils.paths import is_within, normalise_key

logger = get_logger(__name__)

__all__ = ["ValidationIssue", "ValidationReport", "ValidationService"]

#: Two boxes this similar with the same label are almost certainly a mistake.
DUPLICATE_IOU_THRESHOLD = 0.95

#: Boxes smaller than this fraction of the image are flagged for review.
TINY_AREA_FRACTION = 0.0001

ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]


@dataclass(slots=True)
class ValidationIssue:
    """One finding, addressed at an image, an object and possibly a field."""

    severity: Severity
    code: str
    message: str
    image_id: str | None = None
    image_name: str = ""
    annotation_id: str | None = None
    annotation_index: int | None = None
    field: str | None = None

    def location(self) -> str:
        """``image001.jpg > object #2 > label``"""
        parts: list[str] = [self.image_name or "project"]
        if self.annotation_index is not None:
            parts.append(f"object #{self.annotation_index + 1}")
        if self.field:
            parts.append(self.field)
        return " > ".join(parts)

    def render(self) -> str:
        return f"[{self.severity.label}] {self.location()}: {self.message}"


@dataclass
class ValidationReport:
    """The outcome of one validation run."""

    issues: list[ValidationIssue] = field(default_factory=list)
    checked_images: int = 0
    duration_seconds: float = 0.0
    cancelled: bool = False

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity is Severity.WARNING]

    @property
    def infos(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity is Severity.INFO]

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity is Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity is Severity.WARNING)

    @property
    def info_count(self) -> int:
        return sum(1 for i in self.issues if i.severity is Severity.INFO)

    @property
    def ok(self) -> bool:
        """True when nothing would block an export."""
        return self.error_count == 0

    def by_image(self) -> dict[str, list[ValidationIssue]]:
        grouped: dict[str, list[ValidationIssue]] = defaultdict(list)
        for issue in self.issues:
            grouped[issue.image_id or ""].append(issue)
        return dict(grouped)

    def for_image(self, image_id: str) -> list[ValidationIssue]:
        return [i for i in self.issues if i.image_id == image_id]

    def sorted_issues(self) -> list[ValidationIssue]:
        return sorted(self.issues, key=lambda i: (i.severity.rank, i.image_name, i.code))

    def summary(self) -> str:
        if not self.issues:
            return (
                f"No issues found across {self.checked_images:,} images "
                f"({self.duration_seconds:.1f}s)"
            )
        return (
            f"{self.error_count:,} errors · {self.warning_count:,} warnings · "
            f"{self.info_count:,} info across {self.checked_images:,} images "
            f"({self.duration_seconds:.1f}s)"
        )

    def to_rows(self) -> list[dict[str, Any]]:
        """Flat rows for CSV/JSON export of the report."""
        return [
            {
                "severity": issue.severity.value,
                "code": issue.code,
                "message": issue.message,
                "image": issue.image_name,
                "object": (issue.annotation_index + 1) if issue.annotation_index is not None else "",
                "field": issue.field or "",
            }
            for issue in self.sorted_issues()
        ]


class _ValidationRunnable(QRunnable):
    def __init__(self, service: "ValidationService", work: Callable[[], ValidationReport]) -> None:
        super().__init__()
        self._service = service
        self._work = work
        self.setAutoDelete(True)

    def run(self) -> None:  # pragma: no cover - exercised via run_async
        try:
            report = self._work()
        except Exception as exc:  # noqa: BLE001
            logger.error("validation failed", exc_info=exc)
            self._service.failed.emit(str(exc))
            return
        finally:
            self._service._running = False
        self._service.finished.emit(report)


class ValidationService(QObject):
    """Runs the checks and writes the counts back onto each record."""

    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)  # ValidationReport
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

    def run_async(self, project: Project, check_files: bool = True) -> bool:
        if self._running:
            return False
        self._cancel.clear()
        self._running = True
        self._pool.start(
            _ValidationRunnable(
                self,
                lambda: self.validate_project(
                    project,
                    check_files=check_files,
                    progress_cb=self.progress.emit,
                    cancel_check=self._cancel.is_set,
                ),
            )
        )
        return True

    def wait(self, timeout_ms: int = 30_000) -> bool:
        return self._pool.waitForDone(timeout_ms)

    # ------------------------------------------------------------------
    # Whole-project validation
    # ------------------------------------------------------------------

    def validate_project(
        self,
        project: Project,
        *,
        check_files: bool = True,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> ValidationReport:
        started = time.perf_counter()
        report = ValidationReport()
        schema = project.schema_def
        images = list(project.dataset.images)
        total = len(images)

        report.issues.extend(self._project_checks(project))

        # One pass to group by basename and content hash keeps this linear
        # rather than quadratic on a 20,000-image dataset.
        by_name: dict[str, list[ImageRecord]] = defaultdict(list)
        by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
        for record in images:
            by_name[record.file_name.casefold()].append(record)
            if record.sha256:
                by_hash[record.sha256].append(record)

        for index, record in enumerate(images, start=1):
            if cancel_check is not None and cancel_check():
                report.cancelled = True
                break
            issues = self.validate_image(record, schema, check_files=check_files)

            duplicates = by_name[record.file_name.casefold()]
            if len(duplicates) > 1:
                issues.append(
                    ValidationIssue(
                        Severity.WARNING,
                        "file.duplicate_name",
                        f"{len(duplicates)} images share the filename "
                        f"'{record.file_name}'; exported annotations would collide",
                        image_id=record.id,
                        image_name=record.file_name,
                    )
                )
            if record.sha256 and len(by_hash[record.sha256]) > 1:
                others = [r.file_name for r in by_hash[record.sha256] if r.id != record.id]
                issues.append(
                    ValidationIssue(
                        Severity.INFO,
                        "file.duplicate_content",
                        "identical file content to " + ", ".join(others[:3]),
                        image_id=record.id,
                        image_name=record.file_name,
                    )
                )

            # Write the counts back so the browser badges stay accurate.
            record.error_count = sum(1 for i in issues if i.severity is Severity.ERROR)
            record.warning_count = sum(1 for i in issues if i.severity is Severity.WARNING)
            record.validated = True

            report.issues.extend(issues)
            report.checked_images += 1
            if progress_cb is not None:
                progress_cb(index, total)

        report.duration_seconds = time.perf_counter() - started
        return report

    # ------------------------------------------------------------------
    # Per-image validation (pure, unit-testable)
    # ------------------------------------------------------------------

    def validate_image(
        self,
        record: ImageRecord,
        schema: DatasetSchema,
        *,
        check_files: bool = True,
    ) -> list[ValidationIssue]:
        """Every issue for one image. No Qt, no side effects on other records."""
        issues: list[ValidationIssue] = []

        def add(severity: Severity, code: str, message: str, **kwargs: Any) -> None:
            issues.append(
                ValidationIssue(
                    severity,
                    code,
                    message,
                    image_id=record.id,
                    image_name=record.file_name,
                    **kwargs,
                )
            )

        # -- file ------------------------------------------------------
        if record.load_error:
            add(Severity.ERROR, "file.unreadable", record.load_error)
        elif check_files:
            if not record.exists:
                add(
                    Severity.ERROR,
                    "file.missing",
                    f"the image file no longer exists at {record.file_path}",
                )
            elif not record.has_dimensions:
                info = probe_image(record.file_path)
                if not info.ok:
                    add(Severity.ERROR, "file.unreadable", info.error or "cannot decode image")
                else:
                    record.width, record.height = info.width, info.height

        if not record.has_dimensions and not record.load_error:
            add(
                Severity.WARNING,
                "file.dimensions_unknown",
                "image dimensions are unknown, so bounding boxes cannot be bounds-checked",
            )

        # -- annotations ------------------------------------------------
        if not record.annotations:
            add(Severity.INFO, "annotation.none", "image has no annotations")
            return issues

        for index, annotation in enumerate(record.annotations):
            issues.extend(
                self._validate_annotation(record, annotation, index, schema)
            )

        issues.extend(self._duplicate_boxes(record, schema))
        return issues

    # ------------------------------------------------------------------

    def _validate_annotation(
        self,
        record: ImageRecord,
        annotation: Annotation,
        index: int,
        schema: DatasetSchema,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        def add(severity: Severity, code: str, message: str, field_name: str | None = None) -> None:
            issues.append(
                ValidationIssue(
                    severity,
                    code,
                    message,
                    image_id=record.id,
                    image_name=record.file_name,
                    annotation_id=annotation.id,
                    annotation_index=index,
                    field=field_name,
                )
            )

        # -- bbox -------------------------------------------------------
        if annotation.invalid_bbox_raw is not None:
            add(
                Severity.ERROR,
                "bbox.malformed",
                f"bounding box could not be read: {annotation.invalid_bbox_raw!r}",
                "bbox",
            )
        elif annotation.bbox is None:
            add(
                Severity.WARNING,
                "bbox.missing",
                "annotation has no bounding box",
                "bbox",
            )
        else:
            box = annotation.bbox
            if box.is_degenerate():
                add(
                    Severity.ERROR,
                    "bbox.degenerate",
                    f"bounding box has no area ({box.width:.1f} x {box.height:.1f} px)",
                    "bbox",
                )
            if record.has_dimensions:
                if not box.is_within(record.width, record.height):
                    overflow = max(
                        -box.x1, -box.y1,
                        box.x2 - record.width, box.y2 - record.height,
                    )
                    add(
                        Severity.ERROR,
                        "bbox.outside_image",
                        f"bounding box {box} extends {overflow:.0f} px outside the "
                        f"{record.width} x {record.height} image",
                        "bbox",
                    )
                image_area = float(record.width * record.height)
                if image_area > 0 and 0 < box.area < image_area * TINY_AREA_FRACTION:
                    add(
                        Severity.INFO,
                        "bbox.tiny",
                        f"bounding box covers only {box.area / image_area * 100:.3f}% "
                        "of the image",
                        "bbox",
                    )

        # -- fields -----------------------------------------------------
        for definition in schema.fields:
            if definition.type is FieldType.BBOX:
                continue
            value = annotation.get_field(definition.name)
            for message in definition.issues_for(value):
                add(*_classify_field_issue(definition, value, message), definition.name)

            if definition.type is FieldType.OBJECT and value is not None:
                if not isinstance(value, dict):
                    add(
                        Severity.WARNING,
                        "field.nested_malformed",
                        f"'{definition.name}' should be an object of key/value pairs",
                        definition.name,
                    )
            elif definition.type is FieldType.LIST and value is not None:
                if not isinstance(value, list):
                    add(
                        Severity.WARNING,
                        "field.nested_malformed",
                        f"'{definition.name}' should be a list",
                        definition.name,
                    )

        # -- unknown keys (legal, but worth surfacing) -------------------
        known = set(schema.field_names)
        for key in annotation.fields:
            if key in known or key in RESERVED_ANNOTATION_KEYS:
                continue
            add(
                Severity.INFO,
                "field.unknown",
                f"'{key}' is not in the schema; it is preserved and exported anyway",
                key,
            )
        return issues

    def _duplicate_boxes(
        self, record: ImageRecord, schema: DatasetSchema
    ) -> list[ValidationIssue]:
        """Near-identical boxes sharing a label are usually accidental."""
        issues: list[ValidationIssue] = []
        boxed = [
            (index, annotation)
            for index, annotation in enumerate(record.annotations)
            if annotation.bbox is not None
        ]
        label_field = schema.label_field
        for position, (index_a, first) in enumerate(boxed):
            for index_b, second in boxed[position + 1 :]:
                if first.bbox is None or second.bbox is None:
                    continue
                if first.get_field(label_field) != second.get_field(label_field):
                    continue
                iou = first.bbox.iou(second.bbox)
                if iou >= DUPLICATE_IOU_THRESHOLD:
                    issues.append(
                        ValidationIssue(
                            Severity.WARNING,
                            "bbox.duplicate",
                            f"objects #{index_a + 1} and #{index_b + 1} overlap by "
                            f"{iou * 100:.0f}% and share the same label",
                            image_id=record.id,
                            image_name=record.file_name,
                            annotation_id=second.id,
                            annotation_index=index_b,
                            field="bbox",
                        )
                    )
        return issues

    def _project_checks(self, project: Project) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if not project.dataset.images:
            issues.append(
                ValidationIssue(
                    Severity.INFO, "project.empty", "the project contains no images"
                )
            )
        if not project.schema_def.fields:
            issues.append(
                ValidationIssue(
                    Severity.WARNING,
                    "schema.no_fields",
                    "the schema defines no fields, so annotations carry no metadata",
                )
            )
        output = project.export_config.output_folder
        if output is not None:
            for source in project.source_folders:
                try:
                    if is_within(output, source.path):
                        issues.append(
                            ValidationIssue(
                                Severity.WARNING,
                                "project.path_conflict",
                                f"the export folder '{output}' is inside the source "
                                f"folder '{source.path}'; exporting could overwrite "
                                "source data",
                            )
                        )
                        break
                except OSError:
                    continue
        return issues


def _classify_field_issue(
    definition: FieldDefinition, value: Any, message: str
) -> tuple[Severity, str, str]:
    """Map a :meth:`FieldDefinition.issues_for` string onto a code + severity."""
    lowered = message.lower()
    if "required" in lowered:
        return Severity.ERROR, "field.required_missing", message
    if "is not one of" in lowered:
        return Severity.ERROR, "field.invalid_enum", message
    if "below the minimum" in lowered or "above the maximum" in lowered:
        return Severity.WARNING, "field.out_of_range", message
    return Severity.WARNING, "field.type_mismatch", message
