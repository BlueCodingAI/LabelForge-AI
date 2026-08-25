"""Undoable operations.

Every mutation the user can perform on a dataset goes through a
:class:`QUndoCommand` defined here, which is what makes Ctrl+Z work uniformly
across the canvas, the inspector, the object list and the raw JSON editor.

Commands operate on model objects and call back into a small *host* protocol so
they never import the UI layer.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from PyQt6.QtGui import QUndoCommand

from app.models.annotation import Annotation, BBox
from app.models.dataset import ImageRecord
from app.models.schema import DatasetSchema, FieldDefinition

__all__ = [
    "CommandHost",
    "SetFieldCommand",
    "SetBBoxCommand",
    "AddAnnotationCommand",
    "RemoveAnnotationCommand",
    "ReplaceAnnotationsCommand",
    "SetReviewStateCommand",
    "SetImageMetadataCommand",
    "SetSchemaCommand",
    "ApplySuggestionCommand",
    "CommandIds",
]


class CommandIds:
    """Ids used for command merging (e.g. a drag producing many resize steps)."""

    SET_FIELD = 1001
    SET_BBOX = 1002
    SET_IMAGE_METADATA = 1003


class CommandHost(Protocol):
    """The callbacks a command needs to notify the rest of the application."""

    def notify_annotation_changed(self, image_id: str, annotation_id: str) -> None: ...

    def notify_annotations_changed(self, image_id: str) -> None: ...

    def notify_image_changed(self, image_id: str) -> None: ...

    def notify_schema_changed(self) -> None: ...

    def select_annotation(self, annotation_id: str | None) -> None: ...

    def image_by_id(self, image_id: str) -> ImageRecord | None: ...


class _BaseCommand(QUndoCommand):
    """Shared plumbing: resolves the image record and marks it dirty."""

    def __init__(self, host: CommandHost, image_id: str, text: str) -> None:
        super().__init__(text)
        self._host = host
        self._image_id = image_id

    @property
    def image(self) -> ImageRecord | None:
        return self._host.image_by_id(self._image_id)

    def _touch(self) -> None:
        record = self.image
        if record is not None:
            record.touch()


# ---------------------------------------------------------------------------
# Field editing
# ---------------------------------------------------------------------------


class SetFieldCommand(_BaseCommand):
    """Change one annotation field (supports ``dotted.paths``).

    Consecutive edits to the same field merge into a single undo step so that
    typing in a text box does not create one command per keystroke.
    """

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        annotation_id: str,
        path: str,
        new_value: Any,
        *,
        old_value: Any = None,
        had_value: bool = True,
        mergeable: bool = True,
        text: str | None = None,
    ) -> None:
        super().__init__(host, image_id, text or f"Edit {path}")
        self._annotation_id = annotation_id
        self._path = path
        self._new_value = new_value
        self._old_value = old_value
        self._had_value = had_value
        self._mergeable = mergeable

    def id(self) -> int:  # noqa: A003 - Qt API
        return CommandIds.SET_FIELD if self._mergeable else -1

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, SetFieldCommand):
            return False
        if (
            other._annotation_id != self._annotation_id
            or other._path != self._path
            or other._image_id != self._image_id
        ):
            return False
        self._new_value = other._new_value
        return True

    def _annotation(self) -> Annotation | None:
        record = self.image
        return record.find_annotation(self._annotation_id) if record else None

    def redo(self) -> None:
        annotation = self._annotation()
        if annotation is None:
            return
        annotation.set_field(self._path, self._new_value)
        annotation.provenance.mark_human_edit()
        self._touch()
        self._host.notify_annotation_changed(self._image_id, self._annotation_id)

    def undo(self) -> None:
        annotation = self._annotation()
        if annotation is None:
            return
        if self._had_value:
            annotation.set_field(self._path, self._old_value)
        else:
            annotation.remove_field(self._path)
        self._touch()
        self._host.notify_annotation_changed(self._image_id, self._annotation_id)


class SetBBoxCommand(_BaseCommand):
    """Move or resize a bounding box.

    Merging is enabled during an interactive drag and disabled once the mouse
    is released, so one drag equals one undo step.
    """

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        annotation_id: str,
        new_bbox: BBox | None,
        old_bbox: BBox | None,
        *,
        mergeable: bool = False,
        text: str = "Change bounding box",
    ) -> None:
        super().__init__(host, image_id, text)
        self._annotation_id = annotation_id
        self._new = new_bbox.model_copy(deep=True) if new_bbox else None
        self._old = old_bbox.model_copy(deep=True) if old_bbox else None
        self._mergeable = mergeable

    def id(self) -> int:  # noqa: A003
        return CommandIds.SET_BBOX if self._mergeable else -1

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, SetBBoxCommand):
            return False
        if other._annotation_id != self._annotation_id or other._image_id != self._image_id:
            return False
        self._new = other._new
        return True

    def _apply(self, bbox: BBox | None) -> None:
        record = self.image
        if record is None:
            return
        annotation = record.find_annotation(self._annotation_id)
        if annotation is None:
            return
        annotation.bbox = bbox.model_copy(deep=True) if bbox else None
        annotation.provenance.mark_human_edit()
        record.touch()
        self._host.notify_annotation_changed(self._image_id, self._annotation_id)

    def redo(self) -> None:
        self._apply(self._new)

    def undo(self) -> None:
        self._apply(self._old)


# ---------------------------------------------------------------------------
# Annotation lifecycle
# ---------------------------------------------------------------------------


class AddAnnotationCommand(_BaseCommand):
    """Create an annotation (also used for paste and duplicate)."""

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        annotation: Annotation,
        *,
        index: int | None = None,
        text: str = "Add annotation",
        select_after: bool = True,
    ) -> None:
        super().__init__(host, image_id, text)
        self._annotation = annotation
        self._index = index
        self._select_after = select_after

    def redo(self) -> None:
        record = self.image
        if record is None:
            return
        record.add_annotation(self._annotation, self._index)
        self._host.notify_annotations_changed(self._image_id)
        if self._select_after:
            self._host.select_annotation(self._annotation.id)

    def undo(self) -> None:
        record = self.image
        if record is None:
            return
        record.remove_annotation(self._annotation.id)
        self._host.notify_annotations_changed(self._image_id)
        self._host.select_annotation(None)


class RemoveAnnotationCommand(_BaseCommand):
    """Delete an annotation, remembering its position for undo."""

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        annotation_id: str,
        *,
        text: str = "Delete annotation",
    ) -> None:
        super().__init__(host, image_id, text)
        self._annotation_id = annotation_id
        self._removed: Annotation | None = None
        self._index: int = -1

    def redo(self) -> None:
        record = self.image
        if record is None:
            return
        self._index = record.annotation_index(self._annotation_id)
        self._removed = record.remove_annotation(self._annotation_id)
        self._host.notify_annotations_changed(self._image_id)
        self._host.select_annotation(None)

    def undo(self) -> None:
        record = self.image
        if record is None or self._removed is None:
            return
        record.add_annotation(self._removed, self._index if self._index >= 0 else None)
        self._host.notify_annotations_changed(self._image_id)
        self._host.select_annotation(self._removed.id)


class ReplaceAnnotationsCommand(_BaseCommand):
    """Swap an image's whole annotation list.

    Backs the raw-JSON editor and "apply all AI suggestions".
    """

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        new_annotations: Sequence[Annotation],
        *,
        text: str = "Replace annotations",
    ) -> None:
        super().__init__(host, image_id, text)
        self._new = [a.model_copy(deep=True) for a in new_annotations]
        self._old: list[Annotation] | None = None

    def redo(self) -> None:
        record = self.image
        if record is None:
            return
        if self._old is None:
            self._old = [a.model_copy(deep=True) for a in record.annotations]
        record.annotations = [a.model_copy(deep=True) for a in self._new]
        record.touch()
        self._host.notify_annotations_changed(self._image_id)

    def undo(self) -> None:
        record = self.image
        if record is None or self._old is None:
            return
        record.annotations = [a.model_copy(deep=True) for a in self._old]
        record.touch()
        self._host.notify_annotations_changed(self._image_id)


class ApplySuggestionCommand(_BaseCommand):
    """Apply selected fields from an AI suggestion onto one annotation.

    Records AI provenance so the dataset never loses track of which values a
    model produced.
    """

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        annotation_id: str,
        updates: dict[str, Any],
        *,
        bbox: BBox | None = None,
        apply_bbox: bool = False,
        model_name: str | None = None,
        text: str = "Apply AI suggestion",
    ) -> None:
        super().__init__(host, image_id, text)
        self._annotation_id = annotation_id
        self._updates = dict(updates)
        self._bbox = bbox.model_copy(deep=True) if bbox else None
        self._apply_bbox = apply_bbox
        self._model_name = model_name
        self._previous: dict[str, tuple[bool, Any]] = {}
        self._previous_bbox: BBox | None = None
        self._previous_provenance: Any = None
        self._previous_review: Any = None

    def redo(self) -> None:
        record = self.image
        if record is None:
            return
        annotation = record.find_annotation(self._annotation_id)
        if annotation is None:
            return
        self._previous = {
            path: (annotation.has_field(path), annotation.get_field(path))
            for path in self._updates
        }
        self._previous_bbox = annotation.bbox.model_copy(deep=True) if annotation.bbox else None
        self._previous_provenance = annotation.provenance.model_copy(deep=True)
        self._previous_review = annotation.review_state

        for path, value in self._updates.items():
            annotation.set_field(path, value)
        if self._apply_bbox:
            annotation.bbox = self._bbox.model_copy(deep=True) if self._bbox else None
        annotation.provenance.mark_ai_edit(self._model_name)
        record.touch()
        self._host.notify_annotation_changed(self._image_id, self._annotation_id)

    def undo(self) -> None:
        record = self.image
        if record is None:
            return
        annotation = record.find_annotation(self._annotation_id)
        if annotation is None:
            return
        for path, (had, value) in self._previous.items():
            if had:
                annotation.set_field(path, value)
            else:
                annotation.remove_field(path)
        if self._apply_bbox:
            annotation.bbox = (
                self._previous_bbox.model_copy(deep=True) if self._previous_bbox else None
            )
        if self._previous_provenance is not None:
            annotation.provenance = self._previous_provenance
        if self._previous_review is not None:
            annotation.review_state = self._previous_review
        record.touch()
        self._host.notify_annotation_changed(self._image_id, self._annotation_id)


# ---------------------------------------------------------------------------
# Review + image-level state
# ---------------------------------------------------------------------------


class SetReviewStateCommand(_BaseCommand):
    """Approve / reject / flag an image and, optionally, its annotations."""

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        new_state: Any,
        *,
        cascade: bool = True,
        text: str | None = None,
    ) -> None:
        super().__init__(host, image_id, text or f"Mark {getattr(new_state, 'label', new_state)}")
        self._new_state = new_state
        self._cascade = cascade
        self._old_image_state: Any = None
        self._old_annotation_states: dict[str, Any] = {}
        self._old_reviewed: dict[str, bool] = {}

    def redo(self) -> None:
        record = self.image
        if record is None:
            return
        self._old_image_state = record.review_state
        record.review_state = self._new_state
        if self._cascade:
            self._old_annotation_states = {
                a.id: a.review_state for a in record.annotations
            }
            self._old_reviewed = {a.id: a.provenance.reviewed for a in record.annotations}
            reviewed = getattr(self._new_state, "is_settled", False)
            for annotation in record.annotations:
                annotation.review_state = self._new_state
                annotation.provenance.reviewed = bool(reviewed)
        record.touch()
        self._host.notify_image_changed(self._image_id)

    def undo(self) -> None:
        record = self.image
        if record is None:
            return
        if self._old_image_state is not None:
            record.review_state = self._old_image_state
        for annotation in record.annotations:
            if annotation.id in self._old_annotation_states:
                annotation.review_state = self._old_annotation_states[annotation.id]
            if annotation.id in self._old_reviewed:
                annotation.provenance.reviewed = self._old_reviewed[annotation.id]
        record.touch()
        self._host.notify_image_changed(self._image_id)


class SetImageMetadataCommand(_BaseCommand):
    """Edit image-level metadata or tags."""

    def __init__(
        self,
        host: CommandHost,
        image_id: str,
        path: str,
        new_value: Any,
        *,
        is_tags: bool = False,
        text: str | None = None,
    ) -> None:
        super().__init__(host, image_id, text or f"Edit image {path}")
        self._path = path
        self._new_value = new_value
        self._is_tags = is_tags
        self._old_value: Any = None
        self._had_value = False

    def id(self) -> int:  # noqa: A003
        return CommandIds.SET_IMAGE_METADATA

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, SetImageMetadataCommand):
            return False
        if other._path != self._path or other._image_id != self._image_id:
            return False
        self._new_value = other._new_value
        return True

    def redo(self) -> None:
        record = self.image
        if record is None:
            return
        if self._is_tags:
            self._old_value = list(record.tags)
            self._had_value = True
            record.tags = list(self._new_value or [])
        else:
            self._had_value = self._path in record.metadata
            self._old_value = record.metadata.get(self._path)
            metadata = dict(record.metadata)
            metadata[self._path] = self._new_value
            record.metadata = metadata
        record.touch()
        self._host.notify_image_changed(self._image_id)

    def undo(self) -> None:
        record = self.image
        if record is None:
            return
        if self._is_tags:
            record.tags = list(self._old_value or [])
        else:
            metadata = dict(record.metadata)
            if self._had_value:
                metadata[self._path] = self._old_value
            else:
                metadata.pop(self._path, None)
            record.metadata = metadata
        record.touch()
        self._host.notify_image_changed(self._image_id)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class SetSchemaCommand(QUndoCommand):
    """Replace the dataset schema.

    Optional ``field_migrations`` renames keys inside existing annotations so a
    rename in the Schema Manager does not orphan data.
    """

    def __init__(
        self,
        host: CommandHost,
        apply_schema: Any,
        new_schema: DatasetSchema,
        old_schema: DatasetSchema,
        *,
        field_migrations: dict[str, str] | None = None,
        removed_fields: Sequence[str] = (),
        images: Sequence[ImageRecord] = (),
        text: str = "Change schema",
    ) -> None:
        super().__init__(text)
        self._host = host
        self._apply_schema = apply_schema
        self._new_schema = new_schema.model_copy(deep=True)
        self._old_schema = old_schema.model_copy(deep=True)
        self._migrations = dict(field_migrations or {})
        self._removed = list(removed_fields)
        self._images = list(images)
        self._removed_values: dict[tuple[str, str], Any] = {}

    def redo(self) -> None:
        self._apply_schema(self._new_schema)
        for record in self._images:
            changed = False
            for annotation in record.annotations:
                for old_name, new_name in self._migrations.items():
                    if annotation.has_field(old_name):
                        value = annotation.get_field(old_name)
                        annotation.remove_field(old_name)
                        annotation.set_field(new_name, value)
                        changed = True
                for name in self._removed:
                    if annotation.has_field(name):
                        self._removed_values[(annotation.id, name)] = annotation.get_field(name)
                        annotation.remove_field(name)
                        changed = True
            if changed:
                record.touch()
        self._host.notify_schema_changed()

    def undo(self) -> None:
        self._apply_schema(self._old_schema)
        for record in self._images:
            changed = False
            for annotation in record.annotations:
                for old_name, new_name in self._migrations.items():
                    if annotation.has_field(new_name):
                        value = annotation.get_field(new_name)
                        annotation.remove_field(new_name)
                        annotation.set_field(old_name, value)
                        changed = True
                for name in self._removed:
                    key = (annotation.id, name)
                    if key in self._removed_values:
                        annotation.set_field(name, self._removed_values[key])
                        changed = True
            if changed:
                record.touch()
        self._host.notify_schema_changed()


def make_field_definition(name: str, **kwargs: Any) -> FieldDefinition:
    """Small helper so dialogs need not import the model module directly."""
    return FieldDefinition(name=name, **kwargs)
