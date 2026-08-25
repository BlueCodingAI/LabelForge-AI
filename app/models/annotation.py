"""Canonical annotation model.

The two rules that govern this module:

1. **Bounding boxes are canonical.** Internally a box is always
   ``[x1, y1, x2, y2]`` in *original image pixel coordinates*. Zooming or
   panning the GUI never changes these numbers.
2. **Unknown data survives.** Any key found in an imported record that is not
   reserved by the application is kept verbatim in :attr:`Annotation.fields`
   and written back on export, whether or not the active schema knows it.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.constants import (
    ANNOTATION_ID_KEY,
    BBOX_KEY,
    METADATA_KEY,
    MIN_BBOX_SIZE,
    AuthorKind,
    ReviewState,
)

__all__ = [
    "BBox",
    "Provenance",
    "Annotation",
    "utc_now",
    "new_id",
]


def utc_now() -> datetime:
    """Timezone-aware current UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Short, collision-resistant identifier used for annotations and images."""
    return uuid.uuid4().hex[:16]


# ---------------------------------------------------------------------------
# Bounding box
# ---------------------------------------------------------------------------


class BBox(BaseModel):
    """An axis-aligned box in original-image pixel space.

    Instances are normalised on construction so that ``x1 <= x2`` and
    ``y1 <= y2``; a caller may therefore drag a box "backwards" without the
    stored coordinates ever becoming inverted.
    """

    model_config = ConfigDict(validate_assignment=True)

    x1: float
    y1: float
    x2: float
    y2: float

    # -- validation ---------------------------------------------------------

    @field_validator("x1", "y1", "x2", "y2", mode="before")
    @classmethod
    def _coerce_finite(cls, value: Any) -> float:
        if isinstance(value, bool):  # bool is an int subclass; reject explicitly
            raise ValueError("bounding box coordinates must be numbers, not booleans")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bounding box coordinate is not a number: {value!r}") from exc
        if not math.isfinite(number):
            raise ValueError("bounding box coordinates must be finite")
        return number

    @model_validator(mode="after")
    def _normalise_order(self) -> "BBox":
        """Swap inverted corners so the box is always top-left -> bottom-right."""
        x1, x2 = sorted((self.x1, self.x2))
        y1, y2 = sorted((self.y1, self.y2))
        if (x1, y1, x2, y2) != (self.x1, self.y1, self.x2, self.y2):
            # Bypass validate_assignment to avoid recursing through this hook.
            object.__setattr__(self, "x1", x1)
            object.__setattr__(self, "y1", y1)
            object.__setattr__(self, "x2", x2)
            object.__setattr__(self, "y2", y2)
        return self

    # -- construction -------------------------------------------------------

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "BBox":
        """Build a box from a ``[x1, y1, x2, y2]`` sequence.

        Raises:
            ValueError: if the sequence is not four numbers.
        """
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError("bounding box must be a sequence of four numbers")
        if len(values) != 4:
            raise ValueError(
                f"bounding box must contain exactly 4 values, got {len(values)}"
            )
        return cls(x1=values[0], y1=values[1], x2=values[2], y2=values[3])

    @classmethod
    def from_xywh(cls, x: float, y: float, width: float, height: float) -> "BBox":
        """Build a box from top-left corner plus size (COCO-style input)."""
        return cls(x1=x, y1=y, x2=x + width, y2=y + height)

    # -- conversion ---------------------------------------------------------

    def to_list(self, *, as_int: bool = False) -> list[float] | list[int]:
        """Serialise to the canonical ``[x1, y1, x2, y2]`` list."""
        if as_int:
            return [int(round(v)) for v in (self.x1, self.y1, self.x2, self.y2)]
        return [self.x1, self.y1, self.x2, self.y2]

    def to_xywh(self) -> list[float]:
        return [self.x1, self.y1, self.width, self.height]

    # -- geometry -----------------------------------------------------------

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def is_degenerate(self, min_size: float = MIN_BBOX_SIZE) -> bool:
        """True when the box is too small to be a meaningful annotation."""
        return self.width < min_size or self.height < min_size

    def is_within(self, image_width: int, image_height: int, tolerance: float = 0.5) -> bool:
        """True when the box lies inside the image bounds (within ``tolerance``)."""
        return (
            self.x1 >= -tolerance
            and self.y1 >= -tolerance
            and self.x2 <= image_width + tolerance
            and self.y2 <= image_height + tolerance
        )

    def clamped(self, image_width: int, image_height: int) -> "BBox":
        """Return a copy confined to the image, preserving a minimum size."""
        w = float(max(1, image_width))
        h = float(max(1, image_height))
        x1 = min(max(0.0, self.x1), w)
        y1 = min(max(0.0, self.y1), h)
        x2 = min(max(0.0, self.x2), w)
        y2 = min(max(0.0, self.y2), h)
        # Guarantee a non-empty box even if the source was fully outside.
        if x2 - x1 < MIN_BBOX_SIZE:
            if x1 + MIN_BBOX_SIZE <= w:
                x2 = x1 + MIN_BBOX_SIZE
            else:
                x1 = max(0.0, w - MIN_BBOX_SIZE)
                x2 = w
        if y2 - y1 < MIN_BBOX_SIZE:
            if y1 + MIN_BBOX_SIZE <= h:
                y2 = y1 + MIN_BBOX_SIZE
            else:
                y1 = max(0.0, h - MIN_BBOX_SIZE)
                y2 = h
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def translated(self, dx: float, dy: float) -> "BBox":
        return BBox(x1=self.x1 + dx, y1=self.y1 + dy, x2=self.x2 + dx, y2=self.y2 + dy)

    def iou(self, other: "BBox") -> float:
        """Intersection-over-union with ``other`` (0.0 when disjoint)."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def rounded(self, digits: int = 2) -> "BBox":
        return BBox(
            x1=round(self.x1, digits),
            y1=round(self.y1, digits),
            x2=round(self.x2, digits),
            y2=round(self.y2, digits),
        )

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"[{self.x1:.0f}, {self.y1:.0f}, {self.x2:.0f}, {self.y2:.0f}]"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


class Provenance(BaseModel):
    """Tracks whether a human or a model authored the annotation.

    Serialised into the reserved ``_metadata`` key so that downstream training
    pipelines can filter on data quality.
    """

    model_config = ConfigDict(validate_assignment=True)

    created_by: AuthorKind = AuthorKind.HUMAN
    last_modified_by: AuthorKind = AuthorKind.HUMAN
    ai_model: str | None = None
    reviewed: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    modified_at: datetime = Field(default_factory=utc_now)

    def mark_human_edit(self) -> None:
        """Record a human modification, upgrading AI-authored data."""
        if self.created_by is AuthorKind.AI or self.last_modified_by in (
            AuthorKind.AI,
            AuthorKind.AI_THEN_HUMAN,
        ):
            self.last_modified_by = AuthorKind.AI_THEN_HUMAN
        else:
            self.last_modified_by = AuthorKind.HUMAN
        self.modified_at = utc_now()

    def mark_ai_edit(self, model_name: str | None) -> None:
        """Record that a model wrote or rewrote this annotation."""
        self.last_modified_by = AuthorKind.AI
        self.ai_model = model_name
        self.reviewed = False
        self.modified_at = utc_now()

    @property
    def is_ai_touched(self) -> bool:
        return (
            self.created_by in (AuthorKind.AI, AuthorKind.AI_THEN_HUMAN)
            or self.last_modified_by in (AuthorKind.AI, AuthorKind.AI_THEN_HUMAN)
        )

    @classmethod
    def for_ai(cls, model_name: str | None) -> "Provenance":
        return cls(
            created_by=AuthorKind.AI,
            last_modified_by=AuthorKind.AI,
            ai_model=model_name,
            reviewed=False,
        )

    @classmethod
    def for_import(cls) -> "Provenance":
        return cls(created_by=AuthorKind.IMPORT, last_modified_by=AuthorKind.IMPORT)


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------


class Annotation(BaseModel):
    """One annotated object within an image.

    Attributes:
        id: Stable identifier, preserved across save/load cycles.
        bbox: Canonical box, or ``None`` for image-level (box-less) records.
        fields: Every non-reserved key from the source record, verbatim.
        provenance: Human/AI bookkeeping.
        review_state: Position in the human-review workflow.
        invalid_bbox_raw: Original ``bbox`` payload when it could not be
            parsed. Kept so that a malformed import is never silently dropped;
            validation surfaces it as an error and export writes it back.
    """

    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=new_id)
    bbox: BBox | None = None
    fields: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)
    review_state: ReviewState = ReviewState.UNREVIEWED
    invalid_bbox_raw: Any = None

    # -- field access -------------------------------------------------------

    def get_field(self, path: str, default: Any = None) -> Any:
        """Read a field, supporting ``dotted.paths`` into nested objects."""
        if "." not in path:
            return self.fields.get(path, default)
        current: Any = self.fields
        for part in path.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        return current

    def set_field(self, path: str, value: Any) -> None:
        """Write a field, creating intermediate objects for dotted paths."""
        if "." not in path:
            self.fields[path] = value
            return
        parts = path.split(".")
        current = self.fields
        for part in parts[:-1]:
            nested = current.get(part)
            if not isinstance(nested, dict):
                nested = {}
                current[part] = nested
            current = nested
        current[parts[-1]] = value

    def remove_field(self, path: str) -> bool:
        """Delete a field. Returns True when something was removed."""
        if "." not in path:
            return self.fields.pop(path, _MISSING) is not _MISSING
        parts = path.split(".")
        current: Any = self.fields
        for part in parts[:-1]:
            if not isinstance(current, dict) or part not in current:
                return False
            current = current[part]
        if isinstance(current, dict):
            return current.pop(parts[-1], _MISSING) is not _MISSING
        return False

    def has_field(self, path: str) -> bool:
        return self.get_field(path, _MISSING) is not _MISSING

    def iter_field_paths(self) -> Iterator[str]:
        """Yield every leaf path in ``fields``, flattened with dots."""
        yield from _iter_paths(self.fields, prefix="")

    # -- display ------------------------------------------------------------

    def display_label(self, label_field: str = "label") -> str:
        value = self.get_field(label_field)
        if value is None or value == "":
            return "Unlabeled"
        return str(value)

    def summary_chips(self, chip_fields: Iterable[str]) -> list[str]:
        """Short strings for the on-canvas badge, skipping empty values."""
        chips: list[str] = []
        for name in chip_fields:
            value = self.get_field(name)
            if value is None or value == "" or isinstance(value, (dict, list)):
                continue
            chips.append(str(value))
        return chips

    # -- serialisation ------------------------------------------------------

    def to_record(self, *, include_metadata: bool = True, bbox_as_int: bool = False) -> dict[str, Any]:
        """Flatten to the on-disk record shape.

        The result places every custom field at the top level alongside
        ``bbox``, matching the import format shown in the project brief.
        """
        record: dict[str, Any] = {}
        if self.bbox is not None:
            record[BBOX_KEY] = self.bbox.to_list(as_int=bbox_as_int)
        elif self.invalid_bbox_raw is not None:
            record[BBOX_KEY] = self.invalid_bbox_raw
        for key, value in self.fields.items():
            if key in (BBOX_KEY, METADATA_KEY, ANNOTATION_ID_KEY):
                continue
            record[key] = value
        if include_metadata:
            meta = self.provenance.model_dump(mode="json")
            meta["review_state"] = self.review_state.value
            meta["id"] = self.id
            record[METADATA_KEY] = meta
        return record

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Annotation":
        """Parse an on-disk record, preserving every unknown key.

        Never raises for malformed ``bbox`` values: the raw payload is retained
        in :attr:`invalid_bbox_raw` and reported later by the validator.
        """
        if not isinstance(record, dict):
            raise TypeError(f"annotation record must be an object, got {type(record).__name__}")

        bbox: BBox | None = None
        invalid_raw: Any = None
        if BBOX_KEY in record and record[BBOX_KEY] is not None:
            try:
                bbox = BBox.from_sequence(record[BBOX_KEY])
            except (ValueError, TypeError):
                invalid_raw = record[BBOX_KEY]

        meta_blob = record.get(METADATA_KEY)
        provenance = Provenance.for_import()
        review_state = ReviewState.UNREVIEWED
        annotation_id = record.get(ANNOTATION_ID_KEY) or new_id()

        if isinstance(meta_blob, dict):
            known = {k: v for k, v in meta_blob.items() if k in Provenance.model_fields}
            if known:
                try:
                    provenance = Provenance.model_validate(known)
                except Exception:  # noqa: BLE001 - tolerate any foreign shape
                    provenance = Provenance.for_import()
            # A ``_metadata`` block written by some other tool carries no
            # recognisable provenance, so the record stays marked as imported
            # rather than being falsely credited to a human annotator.
            raw_state = meta_blob.get("review_state")
            if isinstance(raw_state, str):
                try:
                    review_state = ReviewState(raw_state)
                except ValueError:
                    review_state = ReviewState.UNREVIEWED
            raw_id = meta_blob.get("id")
            if isinstance(raw_id, str) and raw_id:
                annotation_id = raw_id

        fields = {
            key: value
            for key, value in record.items()
            if key not in (BBOX_KEY, METADATA_KEY, ANNOTATION_ID_KEY)
        }

        return cls(
            id=str(annotation_id),
            bbox=bbox,
            fields=fields,
            provenance=provenance,
            review_state=review_state,
            invalid_bbox_raw=invalid_raw,
        )

    def duplicated(self, *, offset: float = 12.0) -> "Annotation":
        """Deep copy with a fresh id and a slightly offset box."""
        clone = self.model_copy(deep=True)
        clone.id = new_id()
        if clone.bbox is not None:
            clone.bbox = clone.bbox.translated(offset, offset)
        clone.provenance = self.provenance.model_copy(deep=True)
        clone.provenance.modified_at = utc_now()
        return clone


class _Missing:
    """Sentinel distinguishing "absent" from a stored ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover
        return "<missing>"

    def __bool__(self) -> bool:
        return False


_MISSING = _Missing()


def _iter_paths(value: Any, prefix: str) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, dict) and child:
                yield from _iter_paths(child, path)
            else:
                yield path
    elif prefix:
        yield prefix
