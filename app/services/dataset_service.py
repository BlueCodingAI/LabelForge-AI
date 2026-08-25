"""The application's central state hub.

Every panel reads state from, and pushes mutations through, a single
:class:`DatasetService`. Panels never mutate model objects directly; they call
a service method which wraps the change in an undo command and emits a signal.
That is what keeps the canvas, the object list, the inspector, the raw JSON
editor and the browser in agreement.

Signal contract (the whole UI depends on these names):

===========================  ============================================
Signal                        Meaning
===========================  ============================================
``projectChanged``            A different project was loaded/created.
``datasetChanged``            Images were added or removed.
``schemaChanged``             The dataset schema changed.
``currentImageChanged``       Navigation moved to another image.
``imageUpdated``              One image's own state changed.
``annotationsChanged``        An image's annotation list changed.
``annotationUpdated``         One annotation's contents changed.
``selectionChanged``          The selected annotation changed.
``dirtyStateChanged``         Unsaved-changes flag flipped.
``statusMessage``             Transient message for the status bar/toasts.
``newAnnotationDefaultsChanged`` Pre-set values for the next box changed.
===========================  ============================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QUndoStack

from app.constants import (
    MAX_UNDO_STEPS,
    BrowserFilter,
    ReviewState,
    Severity,
)
from app.models.annotation import Annotation, BBox
from app.models.dataset import Dataset, ImageRecord
from app.models.project import Project
from app.models.schema import DatasetSchema, FieldDefinition, SchemaChangeImpact
from app.services.commands import (
    AddAnnotationCommand,
    ApplySuggestionCommand,
    RemoveAnnotationCommand,
    ReplaceAnnotationsCommand,
    SetBBoxCommand,
    SetFieldCommand,
    SetImageMetadataCommand,
    SetReviewStateCommand,
    SetSchemaCommand,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["DatasetService"]


class DatasetService(QObject):
    """Owns the current :class:`Project` and mediates every mutation."""

    projectChanged = pyqtSignal(object)          # Project
    datasetChanged = pyqtSignal()
    schemaChanged = pyqtSignal(object)           # DatasetSchema
    currentImageChanged = pyqtSignal(object, int)  # ImageRecord | None, index
    imageUpdated = pyqtSignal(str)               # image_id
    annotationsChanged = pyqtSignal(str)         # image_id
    annotationUpdated = pyqtSignal(str, str)     # image_id, annotation_id
    selectionChanged = pyqtSignal(object)        # annotation_id | None
    dirtyStateChanged = pyqtSignal(bool)
    newAnnotationDefaultsChanged = pyqtSignal(object)  # dict[str, Any]
    statusMessage = pyqtSignal(str, str)         # message, severity value

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._project = Project()
        self._current_index = -1
        self._selected_annotation_id: str | None = None
        self._undo_stack = QUndoStack(self)
        self._undo_stack.setUndoLimit(MAX_UNDO_STEPS)
        self._undo_stack.cleanChanged.connect(self._on_clean_changed)
        self._last_dirty = False
        self._clipboard: list[Annotation] = []
        self._suspend_signals = False

    # ------------------------------------------------------------------
    # Project access
    # ------------------------------------------------------------------

    @property
    def project(self) -> Project:
        return self._project

    @property
    def dataset(self) -> Dataset:
        return self._project.dataset

    @property
    def schema(self) -> DatasetSchema:
        return self._project.schema_def

    @property
    def undo_stack(self) -> QUndoStack:
        return self._undo_stack

    def set_project(self, project: Project) -> None:
        """Install a freshly created or loaded project."""
        self._project = project
        self._current_index = -1
        self._selected_annotation_id = None
        self._undo_stack.clear()
        self._last_dirty = False
        self.projectChanged.emit(project)
        self.datasetChanged.emit()
        self.schemaChanged.emit(project.schema_def)

        restored = project.ui_state.last_image_id
        index = self.dataset.index_of(restored) if restored else -1
        if index < 0 and len(self.dataset):
            index = 0
        if index >= 0:
            self.set_current_index(index)
        else:
            self.currentImageChanged.emit(None, -1)
        self._emit_dirty()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def current_image(self) -> ImageRecord | None:
        return self.dataset.at(self._current_index)

    @property
    def image_count(self) -> int:
        return len(self.dataset)

    def set_current_index(self, index: int, *, force: bool = False) -> bool:
        """Navigate to ``index``. Returns False when out of range."""
        if not (0 <= index < len(self.dataset)):
            return False
        if index == self._current_index and not force:
            return True
        self._current_index = index
        self._selected_annotation_id = None
        record = self.dataset.at(index)
        if record is not None:
            self._project.ui_state.last_image_id = record.id
        self.currentImageChanged.emit(record, index)
        self.selectionChanged.emit(None)
        return True

    def set_current_image_id(self, image_id: str) -> bool:
        index = self.dataset.index_of(image_id)
        return self.set_current_index(index) if index >= 0 else False

    def next_image(self, *, visible_ids: Sequence[str] | None = None) -> bool:
        """Advance to the next image, honouring the browser's current filter."""
        return self._step(1, visible_ids)

    def previous_image(self, *, visible_ids: Sequence[str] | None = None) -> bool:
        return self._step(-1, visible_ids)

    def _step(self, delta: int, visible_ids: Sequence[str] | None) -> bool:
        if not len(self.dataset):
            return False
        if visible_ids:
            current = self.current_image
            ids = list(visible_ids)
            try:
                position = ids.index(current.id) if current else -1
            except ValueError:
                position = -1
            target = position + delta
            if not (0 <= target < len(ids)):
                return False
            return self.set_current_image_id(ids[target])
        target = self._current_index + delta
        return self.set_current_index(target)

    def first_image(self) -> bool:
        return self.set_current_index(0)

    def last_image(self) -> bool:
        return self.set_current_index(len(self.dataset) - 1)

    def visible_images(
        self, browser_filter: BrowserFilter = BrowserFilter.ALL, query: str = ""
    ) -> list[ImageRecord]:
        return self.dataset.filtered(browser_filter, query)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    @property
    def selected_annotation_id(self) -> str | None:
        return self._selected_annotation_id

    @property
    def selected_annotation(self) -> Annotation | None:
        record = self.current_image
        if record is None or self._selected_annotation_id is None:
            return None
        return record.find_annotation(self._selected_annotation_id)

    def select_annotation(self, annotation_id: str | None) -> None:
        """Set the selected annotation; idempotent, always broadcast once."""
        if annotation_id == self._selected_annotation_id:
            return
        self._selected_annotation_id = annotation_id
        self.selectionChanged.emit(annotation_id)

    def select_annotation_index(self, index: int) -> None:
        record = self.current_image
        if record is None or not (0 <= index < len(record.annotations)):
            self.select_annotation(None)
            return
        self.select_annotation(record.annotations[index].id)

    # ------------------------------------------------------------------
    # Dataset mutation
    # ------------------------------------------------------------------

    def add_images(self, records: Iterable[ImageRecord]) -> int:
        """Append image records (already de-duplicated by the importer)."""
        added = self.dataset.extend(records)
        if added:
            self._project.touch()
            self.datasetChanged.emit()
            if self._current_index < 0:
                self.set_current_index(0)
            self._emit_dirty()
        return added

    def remove_image(self, image_id: str) -> bool:
        index = self.dataset.index_of(image_id)
        if index < 0:
            return False
        self.dataset.remove(image_id)
        self._project.touch()
        self.datasetChanged.emit()
        if self._current_index >= len(self.dataset):
            self.set_current_index(len(self.dataset) - 1, force=True)
        elif index <= self._current_index:
            self.set_current_index(max(0, self._current_index), force=True)
        self._emit_dirty()
        return True

    def clear_dataset(self) -> None:
        self.dataset.clear()
        self._current_index = -1
        self._selected_annotation_id = None
        self._project.touch()
        self.datasetChanged.emit()
        self.currentImageChanged.emit(None, -1)
        self._emit_dirty()

    # ------------------------------------------------------------------
    # Annotation mutation (all undoable)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Defaults applied to the next annotation drawn
    # ------------------------------------------------------------------

    @property
    def new_annotation_defaults(self) -> dict[str, Any]:
        """Values pre-set by the user, applied to the next box drawn."""
        return dict(self._project.ui_state.new_annotation_defaults)

    def set_new_annotation_default(self, path: str, value: Any) -> None:
        """Pre-set one field for boxes created from now on."""
        defaults = dict(self._project.ui_state.new_annotation_defaults)
        if value is None or value == "":
            defaults.pop(path, None)
        else:
            defaults[path] = value
        self._project.ui_state.new_annotation_defaults = defaults
        self._project.touch()
        self.newAnnotationDefaultsChanged.emit(defaults)
        self._emit_dirty()

    def clear_new_annotation_defaults(self) -> None:
        if not self._project.ui_state.new_annotation_defaults:
            return
        self._project.ui_state.new_annotation_defaults = {}
        self._project.touch()
        self.newAnnotationDefaultsChanged.emit({})
        self._emit_dirty()

    def adopt_defaults_from(self, annotation_id: str, *, image_id: str | None = None) -> int:
        """Copy an existing object's field values into the new-object defaults.

        Faster than retyping them when the next few boxes share most of their
        metadata with one already on screen.
        """
        record = self._resolve_image(image_id)
        if record is None:
            return 0
        annotation = record.find_annotation(annotation_id)
        if annotation is None:
            return 0
        defaults = {
            name: _clone_value(annotation.get_field(name))
            for name in self.schema.field_names
            if annotation.has_field(name)
            and annotation.get_field(name) not in (None, "", [], {})
        }
        self._project.ui_state.new_annotation_defaults = defaults
        self._project.touch()
        self.newAnnotationDefaultsChanged.emit(dict(defaults))
        self._emit_dirty()
        return len(defaults)

    def build_new_annotation_fields(self) -> dict[str, Any]:
        """Schema defaults with the user's pre-set values layered on top."""
        values = self.schema.build_default_fields()
        for path, value in self._project.ui_state.new_annotation_defaults.items():
            if "." in path:
                parts = path.split(".")
                cursor = values
                for part in parts[:-1]:
                    nested = cursor.get(part)
                    if not isinstance(nested, dict):
                        nested = {}
                        cursor[part] = nested
                    cursor = nested
                cursor[parts[-1]] = _clone_value(value)
            else:
                values[path] = _clone_value(value)
        return values

    def create_annotation(
        self,
        bbox: BBox | None,
        *,
        image_id: str | None = None,
        fields: dict[str, Any] | None = None,
        select: bool = True,
    ) -> Annotation | None:
        """Create an annotation seeded with the schema and the user's defaults."""
        record = self._resolve_image(image_id)
        if record is None:
            return None
        annotation = Annotation(
            bbox=bbox,
            fields=fields if fields is not None else self.build_new_annotation_fields(),
        )
        annotation.provenance.mark_human_edit()
        self._push(
            AddAnnotationCommand(
                self, record.id, annotation, select_after=select, text="Create annotation"
            )
        )
        return annotation

    def delete_annotation(self, annotation_id: str, *, image_id: str | None = None) -> bool:
        record = self._resolve_image(image_id)
        if record is None or record.find_annotation(annotation_id) is None:
            return False
        self._push(RemoveAnnotationCommand(self, record.id, annotation_id))
        return True

    def duplicate_annotation(
        self, annotation_id: str, *, image_id: str | None = None
    ) -> Annotation | None:
        record = self._resolve_image(image_id)
        if record is None:
            return None
        source = record.find_annotation(annotation_id)
        if source is None:
            return None
        clone = source.duplicated()
        if clone.bbox is not None and record.has_dimensions:
            clone.bbox = clone.bbox.clamped(record.width, record.height)
        self._push(
            AddAnnotationCommand(self, record.id, clone, text="Duplicate annotation")
        )
        return clone

    def set_field(
        self,
        annotation_id: str,
        path: str,
        value: Any,
        *,
        image_id: str | None = None,
        mergeable: bool = True,
    ) -> bool:
        """Edit one annotation field through the undo stack."""
        record = self._resolve_image(image_id)
        if record is None:
            return False
        annotation = record.find_annotation(annotation_id)
        if annotation is None:
            return False
        had = annotation.has_field(path)
        old = annotation.get_field(path)
        if had and _values_equal(old, value):
            return False
        self._push(
            SetFieldCommand(
                self,
                record.id,
                annotation_id,
                path,
                value,
                old_value=old,
                had_value=had,
                mergeable=mergeable,
            )
        )
        return True

    def remove_field(
        self, annotation_id: str, path: str, *, image_id: str | None = None
    ) -> bool:
        """Delete a field from one annotation (checklist/scores row removal)."""
        record = self._resolve_image(image_id)
        if record is None:
            return False
        annotation = record.find_annotation(annotation_id)
        if annotation is None or not annotation.has_field(path):
            return False
        parent_path, _, leaf = path.rpartition(".")
        if parent_path:
            container = annotation.get_field(parent_path)
            if isinstance(container, dict):
                updated = {k: v for k, v in container.items() if k != leaf}
                return self.set_field(
                    annotation_id, parent_path, updated, image_id=image_id, mergeable=False
                )
        old = dict(annotation.fields)
        old.pop(path, None)
        self._push(
            ReplaceAnnotationsCommand(
                self,
                record.id,
                [
                    a.model_copy(deep=True) if a.id != annotation_id else _without_field(a, path)
                    for a in record.annotations
                ],
                text=f"Remove {path}",
            )
        )
        return True

    def set_bbox(
        self,
        annotation_id: str,
        bbox: BBox | None,
        *,
        image_id: str | None = None,
        mergeable: bool = False,
    ) -> bool:
        """Move/resize a box, clamping it to the image first."""
        record = self._resolve_image(image_id)
        if record is None:
            return False
        annotation = record.find_annotation(annotation_id)
        if annotation is None:
            return False
        clamped = bbox
        if bbox is not None and record.has_dimensions:
            clamped = bbox.clamped(record.width, record.height)
        old = annotation.bbox
        if old is not None and clamped is not None and _bbox_equal(old, clamped):
            return False
        self._push(
            SetBBoxCommand(
                self, record.id, annotation_id, clamped, old, mergeable=mergeable
            )
        )
        return True

    def replace_annotations(
        self,
        annotations: Sequence[Annotation],
        *,
        image_id: str | None = None,
        text: str = "Replace annotations",
    ) -> bool:
        """Swap the whole list (raw JSON editor, bulk AI apply)."""
        record = self._resolve_image(image_id)
        if record is None:
            return False
        self._push(ReplaceAnnotationsCommand(self, record.id, annotations, text=text))
        return True

    def apply_suggestion(
        self,
        annotation_id: str,
        updates: dict[str, Any],
        *,
        image_id: str | None = None,
        bbox: BBox | None = None,
        apply_bbox: bool = False,
        model_name: str | None = None,
    ) -> bool:
        record = self._resolve_image(image_id)
        if record is None or not (updates or apply_bbox):
            return False
        if apply_bbox and bbox is not None and record.has_dimensions:
            bbox = bbox.clamped(record.width, record.height)
        self._push(
            ApplySuggestionCommand(
                self,
                record.id,
                annotation_id,
                updates,
                bbox=bbox,
                apply_bbox=apply_bbox,
                model_name=model_name,
            )
        )
        return True

    # ------------------------------------------------------------------
    # Clipboard
    # ------------------------------------------------------------------

    def copy_annotations(self, annotation_ids: Sequence[str]) -> int:
        record = self.current_image
        if record is None:
            return 0
        self._clipboard = [
            a.model_copy(deep=True)
            for a in record.annotations
            if a.id in set(annotation_ids)
        ]
        return len(self._clipboard)

    def paste_annotations(self, *, image_id: str | None = None) -> int:
        record = self._resolve_image(image_id)
        if record is None or not self._clipboard:
            return 0
        self._undo_stack.beginMacro(f"Paste {len(self._clipboard)} annotation(s)")
        pasted = 0
        for source in self._clipboard:
            clone = source.duplicated()
            if clone.bbox is not None and record.has_dimensions:
                clone.bbox = clone.bbox.clamped(record.width, record.height)
            self._push(
                AddAnnotationCommand(
                    self, record.id, clone, text="Paste annotation", select_after=False
                )
            )
            pasted += 1
        self._undo_stack.endMacro()
        return pasted

    @property
    def clipboard_size(self) -> int:
        return len(self._clipboard)

    # ------------------------------------------------------------------
    # Review workflow
    # ------------------------------------------------------------------

    def set_review_state(
        self, state: ReviewState, *, image_id: str | None = None, cascade: bool = True
    ) -> bool:
        record = self._resolve_image(image_id)
        if record is None:
            return False
        self._push(SetReviewStateCommand(self, record.id, state, cascade=cascade))
        return True

    def set_annotation_review_state(
        self, annotation_id: str, state: ReviewState, *, image_id: str | None = None
    ) -> bool:
        record = self._resolve_image(image_id)
        if record is None:
            return False
        annotation = record.find_annotation(annotation_id)
        if annotation is None:
            return False
        old = annotation.review_state
        if old is state:
            return False
        annotation.review_state = state
        annotation.provenance.reviewed = state.is_settled
        record.touch()
        self.annotationUpdated.emit(record.id, annotation_id)
        self.imageUpdated.emit(record.id)
        self._emit_dirty()
        return True

    def set_image_metadata(
        self, path: str, value: Any, *, image_id: str | None = None
    ) -> bool:
        record = self._resolve_image(image_id)
        if record is None:
            return False
        self._push(SetImageMetadataCommand(self, record.id, path, value))
        return True

    def set_image_tags(self, tags: Sequence[str], *, image_id: str | None = None) -> bool:
        record = self._resolve_image(image_id)
        if record is None:
            return False
        self._push(
            SetImageMetadataCommand(
                self, record.id, "tags", list(tags), is_tags=True, text="Edit tags"
            )
        )
        return True

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def apply_schema(
        self,
        new_schema: DatasetSchema,
        *,
        field_migrations: dict[str, str] | None = None,
        removed_fields: Sequence[str] = (),
    ) -> None:
        """Install a new schema, migrating or dropping annotation keys."""
        self._push(
            SetSchemaCommand(
                self,
                self._install_schema,
                new_schema,
                self.schema,
                field_migrations=field_migrations,
                removed_fields=removed_fields,
                images=list(self.dataset.images),
            )
        )

    def _install_schema(self, schema: DatasetSchema) -> None:
        self._project.schema_def = schema
        self._project.touch()

    def schema_change_impact(self, field_name: str, operation: str) -> SchemaChangeImpact:
        """Count annotations that would lose or change data.

        Shown before a destructive Schema Manager edit is committed.
        """
        annotations = 0
        images = 0
        samples: list[str] = []
        for record in self.dataset.images:
            hit = False
            for annotation in record.annotations:
                if annotation.has_field(field_name):
                    annotations += 1
                    hit = True
                    if len(samples) < 5:
                        value = annotation.get_field(field_name)
                        text = str(value)
                        samples.append(text[:60] + ("…" if len(text) > 60 else ""))
            if hit:
                images += 1
        return SchemaChangeImpact(
            field_name=field_name,
            operation=operation,
            affected_annotations=annotations,
            affected_images=images,
            sample_values=samples,
            data_loss=operation.lower() in ("delete", "remove", "retype", "change type"),
        )

    def add_schema_fields(self, fields: Sequence[FieldDefinition]) -> int:
        """Add discovered fields (used by the unknown-field import prompt)."""
        if not fields:
            return 0
        schema = self.schema.model_copy(deep=True)
        added = 0
        for field in fields:
            if not schema.has(field.name):
                schema.add_field(field.model_copy(deep=True))
                added += 1
        if added:
            self.apply_schema(schema)
        return added

    # ------------------------------------------------------------------
    # Dirty tracking
    # ------------------------------------------------------------------

    @property
    def has_unsaved_changes(self) -> bool:
        return self._project.has_unsaved_changes

    def mark_saved(self) -> None:
        self._project.mark_saved()
        self._undo_stack.setClean()
        self._emit_dirty()
        for record in self.dataset.images:
            self.imageUpdated.emit(record.id)

    def _on_clean_changed(self, _clean: bool) -> None:
        self._emit_dirty()

    def _emit_dirty(self) -> None:
        dirty = self.has_unsaved_changes
        if dirty != self._last_dirty:
            self._last_dirty = dirty
            self.dirtyStateChanged.emit(dirty)

    def emit_status(self, message: str, severity: Severity = Severity.INFO) -> None:
        self.statusMessage.emit(message, severity.value)

    # ------------------------------------------------------------------
    # CommandHost protocol
    # ------------------------------------------------------------------

    def image_by_id(self, image_id: str) -> ImageRecord | None:
        return self.dataset.by_id(image_id)

    def notify_annotation_changed(self, image_id: str, annotation_id: str) -> None:
        if self._suspend_signals:
            return
        self.annotationUpdated.emit(image_id, annotation_id)
        self.imageUpdated.emit(image_id)
        self._emit_dirty()

    def notify_annotations_changed(self, image_id: str) -> None:
        if self._suspend_signals:
            return
        self.annotationsChanged.emit(image_id)
        self.imageUpdated.emit(image_id)
        self._emit_dirty()

    def notify_image_changed(self, image_id: str) -> None:
        if self._suspend_signals:
            return
        self.imageUpdated.emit(image_id)
        self._emit_dirty()

    def notify_schema_changed(self) -> None:
        if self._suspend_signals:
            return
        self.schemaChanged.emit(self.schema)
        self._emit_dirty()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _resolve_image(self, image_id: str | None) -> ImageRecord | None:
        if image_id is None:
            return self.current_image
        return self.dataset.by_id(image_id)

    def _push(self, command: Any) -> None:
        self._undo_stack.push(command)


def _clone_value(value: Any) -> Any:
    """Deep-copy a JSON-ish value so defaults never alias a live annotation."""
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    return value


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _bbox_equal(a: BBox, b: BBox) -> bool:
    return all(
        abs(x - y) < 1e-6
        for x, y in zip(a.to_list(), b.to_list())
    )


def _without_field(annotation: Annotation, path: str) -> Annotation:
    clone = annotation.model_copy(deep=True)
    clone.remove_field(path)
    return clone
