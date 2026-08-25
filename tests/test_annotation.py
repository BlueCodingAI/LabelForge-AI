"""Annotation parsing, the preserve-everything rule, and provenance.

The rule under test throughout: importing and re-exporting a record must not
lose a single key, whether or not the active schema knows about it.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.constants import METADATA_KEY, AuthorKind, ReviewState
from app.models.annotation import Annotation, BBox, Provenance


class TestFromRecord:
    def test_round_trip_preserves_every_key(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        result = annotation.to_record(include_metadata=False)
        assert set(result) == set(sample_record)
        for key, value in sample_record.items():
            if key == "bbox":
                assert result[key] == [float(v) for v in value]
            else:
                assert result[key] == value

    def test_unknown_fields_survive(self, sample_record: dict[str, Any]) -> None:
        record = dict(sample_record)
        record["totally_novel_field"] = {"deeply": {"nested": [1, 2, 3]}}
        annotation = Annotation.from_record(record)
        assert annotation.get_field("totally_novel_field.deeply.nested") == [1, 2, 3]
        assert annotation.to_record(include_metadata=False)["totally_novel_field"] == {
            "deeply": {"nested": [1, 2, 3]}
        }

    def test_bbox_is_parsed(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        assert annotation.bbox is not None
        assert annotation.bbox.to_list() == [100.0, 250.0, 400.0, 600.0]

    def test_bbox_is_not_duplicated_into_fields(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        assert "bbox" not in annotation.fields

    def test_missing_bbox_is_allowed(self) -> None:
        annotation = Annotation.from_record({"label": "X"})
        assert annotation.bbox is None
        assert annotation.invalid_bbox_raw is None
        assert "bbox" not in annotation.to_record(include_metadata=False)

    @pytest.mark.parametrize(
        "bad", ["nonsense", [1, 2, 3], {"x": 1}, [1, 2, 3, 4, 5], ["a", "b", "c", "d"]]
    )
    def test_malformed_bbox_is_preserved_not_dropped(self, bad: Any) -> None:
        """A broken bbox must round-trip so the source file is never corrupted."""
        annotation = Annotation.from_record({"bbox": bad, "label": "X"})
        assert annotation.bbox is None
        assert annotation.invalid_bbox_raw == bad
        assert annotation.to_record(include_metadata=False)["bbox"] == bad

    def test_null_bbox_is_not_an_error(self) -> None:
        annotation = Annotation.from_record({"bbox": None, "label": "X"})
        assert annotation.bbox is None and annotation.invalid_bbox_raw is None

    def test_non_dict_record_raises(self) -> None:
        with pytest.raises(TypeError):
            Annotation.from_record(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_metadata_block_is_restored(self) -> None:
        source = Annotation(bbox=BBox(x1=0, y1=0, x2=10, y2=10), fields={"label": "A"})
        source.provenance.mark_ai_edit("qwen-vl")
        source.review_state = ReviewState.AI_SUGGESTED
        restored = Annotation.from_record(source.to_record())
        assert restored.id == source.id
        assert restored.review_state is ReviewState.AI_SUGGESTED
        assert restored.provenance.ai_model == "qwen-vl"
        assert restored.provenance.last_modified_by is AuthorKind.AI

    def test_foreign_metadata_does_not_break_import(self) -> None:
        """Another tool's ``_metadata`` must not abort the import."""
        annotation = Annotation.from_record(
            {"bbox": [0, 0, 5, 5], "label": "A", METADATA_KEY: {"whatever": [1, 2]}}
        )
        assert annotation.bbox is not None
        assert annotation.provenance.created_by is AuthorKind.IMPORT

    def test_metadata_is_excluded_from_fields(self) -> None:
        annotation = Annotation.from_record(
            {"label": "A", METADATA_KEY: {"created_by": "human"}}
        )
        assert METADATA_KEY not in annotation.fields


class TestFieldAccess:
    def test_dotted_get_and_set(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        assert annotation.get_field("checklist_reasoning.q4_feature_d") == 1
        annotation.set_field("checklist_reasoning.q4_feature_d", 0)
        assert annotation.get_field("checklist_reasoning.q4_feature_d") == 0

    def test_set_creates_intermediate_objects(self) -> None:
        annotation = Annotation()
        annotation.set_field("scores.deep.value", 0.75)
        assert annotation.fields == {"scores": {"deep": {"value": 0.75}}}

    def test_get_missing_returns_default(self) -> None:
        annotation = Annotation()
        assert annotation.get_field("nope") is None
        assert annotation.get_field("a.b.c", "fallback") == "fallback"

    def test_has_field_distinguishes_none_from_absent(self) -> None:
        annotation = Annotation(fields={"present": None})
        assert annotation.has_field("present")
        assert not annotation.has_field("absent")

    def test_remove_field(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        assert annotation.remove_field("real_score")
        assert not annotation.has_field("real_score")
        assert not annotation.remove_field("real_score")

    def test_remove_nested_field(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        assert annotation.remove_field("checklist_reasoning.q1_feature_a")
        assert "q1_feature_a" not in annotation.get_field("checklist_reasoning")
        assert "q2_feature_b" in annotation.get_field("checklist_reasoning")

    def test_iter_field_paths_flattens(self, sample_record: dict[str, Any]) -> None:
        paths = set(Annotation.from_record(sample_record).iter_field_paths())
        assert "label" in paths
        assert "checklist_reasoning.q4_feature_d" in paths
        assert "checklist_reasoning" not in paths

    def test_display_label(self) -> None:
        assert Annotation(fields={"label": "A"}).display_label() == "A"
        assert Annotation().display_label() == "Unlabeled"
        assert Annotation(fields={"label": ""}).display_label() == "Unlabeled"
        assert Annotation(fields={"kind": "K"}).display_label("kind") == "K"

    def test_summary_chips_skips_containers_and_blanks(self) -> None:
        annotation = Annotation(
            fields={"label": "A", "empty": "", "obj": {"x": 1}, "conf": "High"}
        )
        assert annotation.summary_chips(["label", "empty", "obj", "conf", "missing"]) == [
            "A",
            "High",
        ]


class TestProvenance:
    def test_human_edit_marks_human(self) -> None:
        provenance = Provenance()
        provenance.mark_human_edit()
        assert provenance.last_modified_by is AuthorKind.HUMAN
        assert not provenance.is_ai_touched

    def test_ai_edit_then_human_becomes_ai_then_human(self) -> None:
        """The three-state provenance the brief asks for (spec 40)."""
        provenance = Provenance.for_ai("qwen-vl")
        assert provenance.last_modified_by is AuthorKind.AI
        provenance.mark_human_edit()
        assert provenance.last_modified_by is AuthorKind.AI_THEN_HUMAN
        assert provenance.is_ai_touched

    def test_ai_edit_clears_reviewed(self) -> None:
        provenance = Provenance(reviewed=True)
        provenance.mark_ai_edit("m")
        assert provenance.reviewed is False
        assert provenance.ai_model == "m"

    def test_modified_at_advances(self) -> None:
        provenance = Provenance()
        before = provenance.modified_at
        provenance.mark_human_edit()
        assert provenance.modified_at >= before

    def test_import_provenance(self) -> None:
        provenance = Provenance.for_import()
        assert provenance.created_by is AuthorKind.IMPORT
        assert not provenance.is_ai_touched


class TestDuplication:
    def test_duplicate_gets_new_id_and_offset(self) -> None:
        source = Annotation(
            bbox=BBox(x1=10, y1=10, x2=50, y2=50), fields={"label": "A"}
        )
        clone = source.duplicated(offset=12)
        assert clone.id != source.id
        assert clone.bbox.to_list() == [22.0, 22.0, 62.0, 62.0]
        assert clone.get_field("label") == "A"

    def test_duplicate_is_a_deep_copy(self, sample_record: dict[str, Any]) -> None:
        source = Annotation.from_record(sample_record)
        clone = source.duplicated()
        clone.set_field("checklist_reasoning.q1_feature_a", 99)
        assert source.get_field("checklist_reasoning.q1_feature_a") == 0

    def test_duplicate_without_bbox(self) -> None:
        clone = Annotation(fields={"label": "A"}).duplicated()
        assert clone.bbox is None


class TestSerialisationOptions:
    def test_integer_bbox_export(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        annotation.bbox = BBox(x1=10.6, y1=20.2, x2=30.5, y2=40.4)
        result = annotation.to_record(include_metadata=False, bbox_as_int=True)
        assert result["bbox"] == [11, 20, 30, 40]

    def test_metadata_can_be_omitted(self, sample_record: dict[str, Any]) -> None:
        annotation = Annotation.from_record(sample_record)
        assert METADATA_KEY not in annotation.to_record(include_metadata=False)
        assert METADATA_KEY in annotation.to_record(include_metadata=True)

    def test_metadata_is_json_safe(self, sample_record: dict[str, Any]) -> None:
        import json

        record = Annotation.from_record(sample_record).to_record()
        json.dumps(record)  # must not raise on datetimes/enums
