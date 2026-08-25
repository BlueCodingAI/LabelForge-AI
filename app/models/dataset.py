"""Dataset container: image records and the in-memory dataset itself."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from app.constants import (
    METADATA_KEY,
    AuthorKind,
    BrowserFilter,
    ImageStatus,
    ReviewState,
)
from app.models.annotation import Annotation, new_id, utc_now

__all__ = ["ImageRecord", "Dataset", "DatasetStatistics"]


class ImageRecord(BaseModel):
    """One image plus its annotations and bookkeeping.

    ``width``/``height`` are lazily populated by the image service; a value of
    ``0`` means "not probed yet", which the validator treats as unknown rather
    than as an error.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    id: str = Field(default_factory=new_id)
    file_path: Path
    width: int = 0
    height: int = 0
    annotations: list[Annotation] = Field(default_factory=list)

    #: Image-level custom metadata (distinct from per-object fields).
    metadata: dict[str, Any] = Field(default_factory=dict)

    tags: list[str] = Field(default_factory=list)
    review_state: ReviewState = ReviewState.UNREVIEWED

    #: Path of the JSON the annotations were imported from, when applicable.
    source_annotation_path: Path | None = None

    #: True when the record has unsaved edits.
    dirty: bool = False

    #: Set by the validation service; cleared when the record changes.
    validated: bool = False
    error_count: int = 0
    warning_count: int = 0

    #: Cached content hash for duplicate detection (SHA-256 hex).
    sha256: str | None = None

    #: Extension point for perceptual hashes (``{"phash": "...", ...}``).
    perceptual_hashes: dict[str, str] = Field(default_factory=dict)

    #: Set when the file is missing or unreadable.
    load_error: str | None = None

    modified_at: datetime = Field(default_factory=utc_now)

    # -- serialisation ------------------------------------------------------

    @field_validator("file_path", "source_annotation_path", mode="before")
    @classmethod
    def _coerce_path(cls, value: Any) -> Any:
        if value is None or isinstance(value, Path):
            return value
        return Path(str(value))

    @field_serializer("file_path")
    def _dump_file_path(self, value: Path) -> str:
        return str(value)

    @field_serializer("source_annotation_path")
    def _dump_source_path(self, value: Path | None) -> str | None:
        return str(value) if value is not None else None

    # -- identity -----------------------------------------------------------

    @property
    def file_name(self) -> str:
        return self.file_path.name

    @property
    def stem(self) -> str:
        return self.file_path.stem

    @property
    def exists(self) -> bool:
        try:
            return self.file_path.is_file()
        except OSError:
            return False

    @property
    def has_dimensions(self) -> bool:
        return self.width > 0 and self.height > 0

    @property
    def dimension_text(self) -> str:
        return f"{self.width} × {self.height}" if self.has_dimensions else "unknown size"

    # -- annotations --------------------------------------------------------

    @property
    def annotation_count(self) -> int:
        return len(self.annotations)

    @property
    def is_annotated(self) -> bool:
        return bool(self.annotations)

    def find_annotation(self, annotation_id: str) -> Annotation | None:
        for annotation in self.annotations:
            if annotation.id == annotation_id:
                return annotation
        return None

    def annotation_index(self, annotation_id: str) -> int:
        for i, annotation in enumerate(self.annotations):
            if annotation.id == annotation_id:
                return i
        return -1

    def add_annotation(self, annotation: Annotation, index: int | None = None) -> None:
        annotations = list(self.annotations)
        if index is None or index >= len(annotations):
            annotations.append(annotation)
        else:
            annotations.insert(max(0, index), annotation)
        self.annotations = annotations
        self.touch()

    def remove_annotation(self, annotation_id: str) -> Annotation | None:
        for i, annotation in enumerate(self.annotations):
            if annotation.id == annotation_id:
                annotations = list(self.annotations)
                removed = annotations.pop(i)
                self.annotations = annotations
                self.touch()
                return removed
        return None

    def touch(self) -> None:
        """Mark the record modified and invalidate cached validation state."""
        self.dirty = True
        self.validated = False
        self.modified_at = utc_now()

    # -- derived state ------------------------------------------------------

    @property
    def is_ai_generated(self) -> bool:
        return any(a.provenance.is_ai_touched for a in self.annotations)

    @property
    def is_human_edited(self) -> bool:
        return any(
            a.provenance.last_modified_by in (AuthorKind.HUMAN, AuthorKind.AI_THEN_HUMAN)
            for a in self.annotations
        )

    @property
    def needs_review(self) -> bool:
        if self.review_state in (ReviewState.APPROVED, ReviewState.REJECTED):
            return False
        return any(
            a.review_state in (ReviewState.UNREVIEWED, ReviewState.AI_SUGGESTED)
            for a in self.annotations
        )

    def status(self) -> ImageStatus:
        """Primary badge shown in the dataset browser."""
        if self.load_error or self.error_count:
            return ImageStatus.ERROR
        if self.dirty:
            return ImageStatus.MODIFIED
        if not self.annotations:
            return ImageStatus.UNANNOTATED
        if self.is_ai_generated and self.needs_review:
            return ImageStatus.AI_GENERATED
        if self.needs_review:
            return ImageStatus.NEEDS_REVIEW
        if self.validated:
            return ImageStatus.VALIDATED
        return ImageStatus.ANNOTATED

    def matches_filter(self, browser_filter: BrowserFilter) -> bool:
        match browser_filter:
            case BrowserFilter.ALL:
                return True
            case BrowserFilter.ANNOTATED:
                return self.is_annotated
            case BrowserFilter.UNANNOTATED:
                return not self.is_annotated
            case BrowserFilter.MODIFIED:
                return self.dirty
            case BrowserFilter.VALIDATED:
                return self.validated and not self.error_count
            case BrowserFilter.NEEDS_REVIEW:
                return self.needs_review
            case BrowserFilter.AI_GENERATED:
                return self.is_ai_generated
            case BrowserFilter.ERRORS:
                return bool(self.error_count) or self.load_error is not None
        return True

    def matches_search(self, query: str) -> bool:
        """Case-insensitive search over filename, tags and annotation values."""
        if not query:
            return True
        needle = query.strip().lower()
        if not needle:
            return True
        if needle in self.file_name.lower():
            return True
        if any(needle in tag.lower() for tag in self.tags):
            return True
        if _search_container(self.metadata, needle):
            return True
        for annotation in self.annotations:
            if _search_container(annotation.fields, needle):
                return True
        return False

    # -- record shape -------------------------------------------------------

    def to_annotation_records(
        self, *, include_metadata: bool = True, bbox_as_int: bool = False
    ) -> list[dict[str, Any]]:
        return [
            a.to_record(include_metadata=include_metadata, bbox_as_int=bbox_as_int)
            for a in self.annotations
        ]

    def load_annotation_records(self, records: Iterable[dict[str, Any]]) -> list[str]:
        """Replace annotations from raw records; returns per-record warnings."""
        warnings: list[str] = []
        parsed: list[Annotation] = []
        for i, record in enumerate(records):
            try:
                parsed.append(Annotation.from_record(record))
            except Exception as exc:  # noqa: BLE001 - never lose the whole file
                warnings.append(f"record #{i + 1}: {exc}")
        self.annotations = parsed
        return warnings


class DatasetStatistics(BaseModel):
    """Aggregate figures shown in the statistics dashboard."""

    total_images: int = 0
    annotated_images: int = 0
    unannotated_images: int = 0
    total_annotations: int = 0
    average_annotations_per_image: float = 0.0
    human_edited_annotations: int = 0
    ai_generated_annotations: int = 0
    reviewed_images: int = 0
    error_images: int = 0
    validation_errors: int = 0
    validation_warnings: int = 0
    missing_files: int = 0
    duplicate_groups: int = 0

    #: ``{field_name: {value: count}}`` for enum-like fields.
    field_distributions: dict[str, dict[str, int]] = Field(default_factory=dict)

    #: ``{field_name: {"min": .., "max": .., "mean": ..}}`` for numeric fields.
    numeric_summaries: dict[str, dict[str, float]] = Field(default_factory=dict)

    review_distribution: dict[str, int] = Field(default_factory=dict)
    bbox_area_summary: dict[str, float] = Field(default_factory=dict)


class Dataset(BaseModel):
    """The ordered collection of image records held by a project."""

    model_config = ConfigDict(validate_assignment=True)

    images: list[ImageRecord] = Field(default_factory=list)

    # -- container protocol -------------------------------------------------

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self) -> Iterator[ImageRecord]:  # type: ignore[override]
        return iter(self.images)

    def __bool__(self) -> bool:
        return bool(self.images)

    # -- lookup -------------------------------------------------------------

    def at(self, index: int) -> ImageRecord | None:
        if 0 <= index < len(self.images):
            return self.images[index]
        return None

    def by_id(self, image_id: str) -> ImageRecord | None:
        return self._id_index().get(image_id)

    def index_of(self, image_id: str) -> int:
        for i, record in enumerate(self.images):
            if record.id == image_id:
                return i
        return -1

    def by_path(self, path: Path | str) -> ImageRecord | None:
        target = _normalise_path(path)
        for record in self.images:
            if _normalise_path(record.file_path) == target:
                return record
        return None

    def contains_path(self, path: Path | str) -> bool:
        return self.by_path(path) is not None

    def _id_index(self) -> dict[str, ImageRecord]:
        return {record.id: record for record in self.images}

    # -- mutation -----------------------------------------------------------

    def add(self, record: ImageRecord) -> None:
        self.images = [*self.images, record]

    def extend(self, records: Iterable[ImageRecord]) -> int:
        new_records = list(records)
        if not new_records:
            return 0
        self.images = [*self.images, *new_records]
        return len(new_records)

    def remove(self, image_id: str) -> ImageRecord | None:
        for i, record in enumerate(self.images):
            if record.id == image_id:
                images = list(self.images)
                removed = images.pop(i)
                self.images = images
                return removed
        return None

    def clear(self) -> None:
        self.images = []

    def sort_by_name(self) -> None:
        self.images = sorted(self.images, key=lambda r: _natural_key(r.file_name))

    # -- derived ------------------------------------------------------------

    @property
    def dirty_images(self) -> list[ImageRecord]:
        return [record for record in self.images if record.dirty]

    @property
    def has_unsaved_changes(self) -> bool:
        return any(record.dirty for record in self.images)

    @property
    def total_annotations(self) -> int:
        return sum(record.annotation_count for record in self.images)

    def mark_all_clean(self) -> None:
        for record in self.images:
            record.dirty = False

    def filtered(
        self, browser_filter: BrowserFilter = BrowserFilter.ALL, query: str = ""
    ) -> list[ImageRecord]:
        return [
            record
            for record in self.images
            if record.matches_filter(browser_filter) and record.matches_search(query)
        ]

    def all_tags(self) -> list[str]:
        tags: set[str] = set()
        for record in self.images:
            tags.update(record.tags)
            for annotation in record.annotations:
                value = annotation.get_field("tags")
                if isinstance(value, list):
                    tags.update(str(t) for t in value)
        return sorted(tags)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _normalise_path(path: Path | str) -> str:
    """Case-folded, resolved path string suitable for identity comparison.

    Windows paths are compared case-insensitively; ``resolve`` is attempted but
    falls back to ``absolute`` so that missing files still compare correctly.
    """
    p = Path(path)
    try:
        resolved = p.resolve(strict=False)
    except (OSError, RuntimeError):
        resolved = p.absolute() if not p.is_absolute() else p
    return str(resolved).replace("\\", "/").casefold()


def _natural_key(name: str) -> list[Any]:
    """Sort key so that ``img2`` precedes ``img10``."""
    import re

    parts = re.split(r"(\d+)", name.casefold())
    return [int(part) if part.isdigit() else part for part in parts]


def _search_container(container: Any, needle: str) -> bool:
    """Recursive case-insensitive substring search over JSON-ish data."""
    if isinstance(container, dict):
        for key, value in container.items():
            if key == METADATA_KEY:
                continue
            if needle in str(key).lower() or _search_container(value, needle):
                return True
        return False
    if isinstance(container, (list, tuple)):
        return any(_search_container(item, needle) for item in container)
    if container is None:
        return False
    return needle in str(container).lower()
