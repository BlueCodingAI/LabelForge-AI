"""The central hub: mutation routing, undo/redo and signal emission.

Spec section 20 (undo/redo) plus the selection-synchronisation contract that
the canvas, object list and inspector all depend on.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.constants import BrowserFilter, ReviewState
from app.models.annotation import Annotation, BBox
from app.models.dataset import ImageRecord
from app.models.schema import FieldDefinition


def _record(tmp_path: Any, name: str = "img.jpg", **kwargs: Any) -> ImageRecord:
    return ImageRecord(file_path=tmp_path / name, width=1000, height=800, **kwargs)


class TestNavigation:
    def test_navigation_bounds(self, populated_service: Any) -> None:
        service = populated_service
        assert service.image_count == 3
        assert service.set_current_index(0)
        assert not service.previous_image()
        assert service.next_image() and service.current_index == 1
        assert service.next_image() and service.current_index == 2
        assert not service.next_image()

    def test_navigation_respects_visible_ids(self, populated_service: Any) -> None:
        """Next/Previous must follow the browser's filter, not raw order."""
        service = populated_service
        ids = [record.id for record in service.dataset.images]
        subset = [ids[0], ids[2]]
        service.set_current_index(0)
        assert service.next_image(visible_ids=subset)
        assert service.current_image.id == ids[2]

    def test_selection_clears_on_navigation(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        service.select_annotation(annotation.id)
        assert service.selected_annotation_id == annotation.id
        service.set_current_index(1)
        assert service.selected_annotation_id is None

    def test_first_and_last(self, populated_service: Any) -> None:
        service = populated_service
        assert service.last_image() and service.current_index == 2
        assert service.first_image() and service.current_index == 0


class TestFieldEditing:
    def test_set_field_is_undoable(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        original = annotation.get_field("label")

        service.set_field(annotation.id, "label", "ChangedValue")
        assert annotation.get_field("label") == "ChangedValue"
        service.undo_stack.undo()
        assert annotation.get_field("label") == original
        service.undo_stack.redo()
        assert annotation.get_field("label") == "ChangedValue"

    def test_setting_the_same_value_creates_no_undo_step(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        before = service.undo_stack.count()
        service.set_field(annotation.id, "label", annotation.get_field("label"))
        assert service.undo_stack.count() == before

    def test_new_field_undo_removes_it_entirely(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        service.set_field(annotation.id, "brand_new", 5)
        assert annotation.has_field("brand_new")
        service.undo_stack.undo()
        assert not annotation.has_field("brand_new"), "undo must not leave a null behind"

    def test_nested_path_editing(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        service.set_field(annotation.id, "checklist_reasoning.q1_feature_a", 1)
        assert annotation.get_field("checklist_reasoning.q1_feature_a") == 1
        service.undo_stack.undo()
        assert annotation.get_field("checklist_reasoning.q1_feature_a") == 0

    def test_edit_marks_human_provenance(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        service.set_field(annotation.id, "label", "X")
        assert annotation.provenance.last_modified_by.value in ("human", "ai_then_human")

    def test_consecutive_edits_to_one_field_merge(self, populated_service: Any) -> None:
        """Typing must not produce one undo step per keystroke."""
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        before = service.undo_stack.count()
        for text in ("a", "ab", "abc", "abcd"):
            service.set_field(annotation.id, "notes", text, mergeable=True)
        assert service.undo_stack.count() == before + 1
        assert annotation.get_field("notes") == "abcd"


class TestBBoxEditing:
    def test_set_bbox_clamps_to_image(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        annotation = record.annotations[0]
        service.set_bbox(annotation.id, BBox(x1=-100, y1=-100, x2=99999, y2=99999))
        assert annotation.bbox.is_within(record.width, record.height)

    def test_bbox_undo(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        original = annotation.bbox.to_list()
        service.set_bbox(annotation.id, BBox(x1=1, y1=2, x2=51, y2=52))
        service.undo_stack.undo()
        assert annotation.bbox.to_list() == original

    def test_drag_merges_into_one_step(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        before = service.undo_stack.count()
        for offset in range(1, 6):  # a drag emits many intermediate positions
            service.set_bbox(
                annotation.id,
                BBox(x1=offset, y1=offset, x2=100 + offset, y2=100 + offset),
                mergeable=True,
            )
        assert service.undo_stack.count() == before + 1


class TestAnnotationLifecycle:
    def test_create_seeds_from_schema(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.create_annotation(BBox(x1=0, y1=0, x2=50, y2=50))
        assert annotation is not None
        for name in service.schema.field_names:
            assert annotation.has_field(name)

    def test_create_selects_the_new_object(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.create_annotation(BBox(x1=0, y1=0, x2=50, y2=50))
        assert service.selected_annotation_id == annotation.id

    def test_delete_and_undo_restores_position(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        assert len(record.annotations) >= 2
        target = record.annotations[0]
        service.delete_annotation(target.id)
        assert record.find_annotation(target.id) is None
        service.undo_stack.undo()
        assert record.annotations[0].id == target.id, "must return to its original index"

    def test_duplicate_offsets_and_clamps(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        source = record.annotations[0]
        clone = service.duplicate_annotation(source.id)
        assert clone is not None and clone.id != source.id
        assert clone.bbox.is_within(record.width, record.height)

    def test_copy_paste(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        source = service.current_image.annotations[0]
        assert service.copy_annotations([source.id]) == 1
        service.set_current_index(2)  # the unannotated image
        target = service.current_image
        assert target.annotation_count == 0
        assert service.paste_annotations() == 1
        assert target.annotation_count == 1
        assert target.annotations[0].id != source.id

    def test_paste_is_one_undo_step(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        ids = [a.id for a in service.current_image.annotations]
        service.copy_annotations(ids)
        service.set_current_index(2)
        before = service.undo_stack.count()
        service.paste_annotations()
        assert service.undo_stack.count() == before + 1
        service.undo_stack.undo()
        assert service.current_image.annotation_count == 0

    def test_replace_annotations_round_trips(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        original_count = record.annotation_count
        service.replace_annotations([Annotation(bbox=BBox(x1=1, y1=1, x2=9, y2=9))])
        assert record.annotation_count == 1
        service.undo_stack.undo()
        assert record.annotation_count == original_count


class TestSignals:
    def test_signals_fire_on_edit(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]

        seen: dict[str, Any] = {}
        service.annotationUpdated.connect(lambda i, a: seen.setdefault("updated", (i, a)))
        service.imageUpdated.connect(lambda i: seen.setdefault("image", i))
        service.set_field(annotation.id, "label", "SignalTest")

        assert seen["updated"] == (service.current_image.id, annotation.id)
        assert seen["image"] == service.current_image.id

    def test_selection_signal_is_emitted_once(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        events: list[Any] = []
        service.selectionChanged.connect(events.append)
        service.select_annotation(annotation.id)
        service.select_annotation(annotation.id)  # idempotent
        assert events == [annotation.id]

    def test_dirty_signal(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        states: list[bool] = []
        service.dirtyStateChanged.connect(states.append)
        service.set_field(service.current_image.annotations[0].id, "label", "Dirty")
        assert states == [True]
        service.mark_saved()
        assert states == [True, False]


class TestSchemaOperations:
    def test_add_schema_fields(self, populated_service: Any) -> None:
        service = populated_service
        added = service.add_schema_fields([FieldDefinition(name="freshly_added")])
        assert added == 1
        assert service.schema.has("freshly_added")

    def test_adding_an_existing_field_is_a_no_op(self, populated_service: Any) -> None:
        service = populated_service
        assert service.add_schema_fields([FieldDefinition(name="label")]) == 0

    def test_schema_change_impact_counts_real_usage(self, populated_service: Any) -> None:
        impact = populated_service.schema_change_impact("label", "Delete")
        assert impact.affected_annotations > 0
        assert impact.affected_images > 0
        assert impact.data_loss
        assert impact.sample_values

    def test_impact_of_an_unused_field_is_zero(self, populated_service: Any) -> None:
        impact = populated_service.schema_change_impact("never_used", "Delete")
        assert impact.affected_annotations == 0
        assert not impact.is_destructive

    def test_rename_migration_moves_data(self, populated_service: Any) -> None:
        service = populated_service
        new_schema = service.schema.model_copy(deep=True)
        new_schema.rename_field("label", "category")
        service.apply_schema(new_schema, field_migrations={"label": "category"})

        record = service.dataset.images[0]
        annotation = record.annotations[0]
        assert annotation.has_field("category")
        assert not annotation.has_field("label")

        service.undo_stack.undo()
        assert annotation.has_field("label")
        assert not annotation.has_field("category")

    def test_delete_migration_restores_values_on_undo(self, populated_service: Any) -> None:
        service = populated_service
        annotation = service.dataset.images[0].annotations[0]
        original = annotation.get_field("real_score")

        new_schema = service.schema.model_copy(deep=True)
        service.apply_schema(new_schema, removed_fields=["real_score"])
        assert not annotation.has_field("real_score")
        service.undo_stack.undo()
        assert annotation.get_field("real_score") == original


class TestReviewWorkflow:
    def test_image_review_cascades_to_annotations(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        service.set_review_state(ReviewState.APPROVED)
        record = service.current_image
        assert record.review_state is ReviewState.APPROVED
        assert all(a.review_state is ReviewState.APPROVED for a in record.annotations)
        assert all(a.provenance.reviewed for a in record.annotations)

    def test_review_undo(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        before = record.review_state
        service.set_review_state(ReviewState.REJECTED)
        service.undo_stack.undo()
        assert record.review_state is before

    def test_per_annotation_review(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        service.set_annotation_review_state(annotation.id, ReviewState.APPROVED)
        assert annotation.review_state is ReviewState.APPROVED
        assert annotation.provenance.reviewed


class TestFiltering:
    def test_filters_partition_the_dataset(self, populated_service: Any) -> None:
        service = populated_service
        assert len(service.visible_images(BrowserFilter.ALL)) == 3
        assert len(service.visible_images(BrowserFilter.UNANNOTATED)) == 1
        assert len(service.visible_images(BrowserFilter.ANNOTATED)) == 2

    def test_modified_filter_tracks_edits(self, populated_service: Any) -> None:
        service = populated_service
        assert len(service.visible_images(BrowserFilter.MODIFIED)) == 0
        service.set_current_index(0)
        service.set_field(service.current_image.annotations[0].id, "label", "Edited")
        assert len(service.visible_images(BrowserFilter.MODIFIED)) == 1

    def test_search_matches_filename_and_field_values(self, populated_service: Any) -> None:
        service = populated_service
        assert len(service.visible_images(BrowserFilter.ALL, "img001")) == 1
        assert len(service.visible_images(BrowserFilter.ALL, "ObjectTypeA")) == 2
        assert len(service.visible_images(BrowserFilter.ALL, "zzzz")) == 0

    def test_search_is_case_insensitive(self, populated_service: Any) -> None:
        assert len(populated_service.visible_images(BrowserFilter.ALL, "objecttypea")) == 2


class TestDatasetMutation:
    def test_remove_image_adjusts_current_index(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(2)
        service.remove_image(service.dataset.images[0].id)
        assert service.image_count == 2
        assert 0 <= service.current_index < 2

    def test_clear_dataset(self, populated_service: Any) -> None:
        service = populated_service
        service.clear_dataset()
        assert service.image_count == 0
        assert service.current_image is None
