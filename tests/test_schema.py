"""Dynamic schema: definitions, validation, inference and mutation.

Spec sections 15 and 61. The recurring theme: nothing about the field set is
hard-coded, and inference produces types a human would have chosen.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from app.constants import RESERVED_ANNOTATION_KEYS, FieldType
from app.models.schema import (
    DatasetSchema,
    FieldDefinition,
    default_schema,
    infer_field_type,
    infer_schema_from_records,
    is_valid_field_name,
)


class TestFieldNames:
    @pytest.mark.parametrize("name", ["label", "real_score", "q1_feature_a", "_private", "a-b"])
    def test_valid_names(self, name: str) -> None:
        assert is_valid_field_name(name)

    @pytest.mark.parametrize("name", ["", "1abc", "has space", "dot.ted", "bad!", "café☕"])
    def test_invalid_names(self, name: str) -> None:
        assert not is_valid_field_name(name)

    @pytest.mark.parametrize("name", sorted(RESERVED_ANNOTATION_KEYS))
    def test_reserved_names_are_refused(self, name: str) -> None:
        assert not is_valid_field_name(name)
        with pytest.raises((ValueError, ValidationError)):
            FieldDefinition(name=name)


class TestFieldDefaults:
    @pytest.mark.parametrize(
        "field_type,expected",
        [
            (FieldType.STRING, ""),
            (FieldType.MULTILINE_TEXT, ""),
            (FieldType.INTEGER, 0),
            (FieldType.FLOAT, 0.0),
            (FieldType.BOOLEAN, False),
            (FieldType.LIST, []),
            (FieldType.OBJECT, {}),
            (FieldType.BBOX, None),
        ],
    )
    def test_type_defaults(self, field_type: FieldType, expected: Any) -> None:
        assert FieldDefinition(name="f", type=field_type).default_value() == expected

    def test_enum_default_is_first_option(self) -> None:
        field = FieldDefinition(name="f", type=FieldType.ENUM, options=["A", "B"])
        assert field.default_value() == "A"

    def test_explicit_default_wins(self) -> None:
        field = FieldDefinition(name="f", type=FieldType.ENUM, options=["A", "B"], default="B")
        assert field.default_value() == "B"

    def test_mutable_default_is_copied(self) -> None:
        """Two annotations must not share one dict."""
        field = FieldDefinition(name="f", type=FieldType.OBJECT, default={"a": 1})
        first, second = field.default_value(), field.default_value()
        first["a"] = 99
        assert second["a"] == 1


class TestCoercion:
    def test_integer_coercion(self) -> None:
        field = FieldDefinition(name="n", type=FieldType.INTEGER)
        assert field.coerce("42") == 42
        assert field.coerce(42.6) == 43
        assert field.coerce("") is None

    def test_float_coercion(self) -> None:
        field = FieldDefinition(name="n", type=FieldType.FLOAT)
        assert field.coerce("0.5") == 0.5
        assert field.coerce(1) == 1.0

    @pytest.mark.parametrize(
        "value,expected",
        [("true", True), ("YES", True), ("1", True), ("false", False), ("no", False), ("", False)],
    )
    def test_boolean_coercion(self, value: str, expected: bool) -> None:
        assert FieldDefinition(name="b", type=FieldType.BOOLEAN).coerce(value) is expected

    def test_boolean_rejects_nonsense(self) -> None:
        with pytest.raises(ValueError):
            FieldDefinition(name="b", type=FieldType.BOOLEAN).coerce("maybe")

    def test_list_from_csv(self) -> None:
        field = FieldDefinition(name="tags", type=FieldType.LIST)
        assert field.coerce("a, b ,c") == ["a", "b", "c"]
        assert field.coerce("") == []

    def test_object_requires_mapping(self) -> None:
        with pytest.raises(ValueError):
            FieldDefinition(name="o", type=FieldType.OBJECT).coerce([1, 2])

    def test_none_passes_through(self) -> None:
        assert FieldDefinition(name="n", type=FieldType.INTEGER).coerce(None) is None


class TestValidationIssues:
    def test_required_empty_reports(self) -> None:
        field = FieldDefinition(name="label", type=FieldType.STRING, required=True)
        assert field.issues_for(None)
        assert field.issues_for("")
        assert not field.issues_for("value")

    def test_optional_empty_is_fine(self) -> None:
        assert not FieldDefinition(name="x", type=FieldType.STRING).issues_for(None)

    def test_enum_value_outside_options(self) -> None:
        field = FieldDefinition(name="c", type=FieldType.ENUM, options=["High", "Low"])
        assert not field.issues_for("High")
        issues = field.issues_for("Medium")
        assert issues and "Medium" in issues[0]

    def test_enum_without_options_accepts_anything(self) -> None:
        assert not FieldDefinition(name="c", type=FieldType.ENUM).issues_for("whatever")

    def test_numeric_range(self) -> None:
        field = FieldDefinition(name="s", type=FieldType.FLOAT, minimum=0.0, maximum=1.0)
        assert not field.issues_for(0.5)
        assert field.issues_for(-0.1)
        assert field.issues_for(1.1)

    def test_minimum_above_maximum_is_rejected(self) -> None:
        with pytest.raises((ValueError, ValidationError)):
            FieldDefinition(name="s", type=FieldType.FLOAT, minimum=5, maximum=1)

    def test_type_mismatches(self) -> None:
        assert FieldDefinition(name="n", type=FieldType.INTEGER).issues_for("abc")
        assert FieldDefinition(name="b", type=FieldType.BOOLEAN).issues_for("yes")
        assert FieldDefinition(name="l", type=FieldType.LIST).issues_for({"a": 1})
        assert FieldDefinition(name="o", type=FieldType.OBJECT).issues_for([1])
        assert FieldDefinition(name="s", type=FieldType.STRING).issues_for({"a": 1})

    def test_whole_float_passes_integer_check(self) -> None:
        assert not FieldDefinition(name="n", type=FieldType.INTEGER).issues_for(3.0)


class TestInference:
    def test_bbox_by_name_and_shape(self) -> None:
        assert infer_field_type([[1, 2, 3, 4]], key="bbox")[0] is FieldType.BBOX

    def test_integer_vs_float(self) -> None:
        assert infer_field_type([1, 2, 3])[0] is FieldType.INTEGER
        assert infer_field_type([1, 2.5])[0] is FieldType.FLOAT

    def test_boolean(self) -> None:
        assert infer_field_type([True, False])[0] is FieldType.BOOLEAN

    def test_object_and_list(self) -> None:
        assert infer_field_type([{"a": 1}])[0] is FieldType.OBJECT
        assert infer_field_type([[1, 2, 3]])[0] is FieldType.LIST

    def test_small_vocabulary_becomes_enum(self) -> None:
        field_type, options = infer_field_type(["High", "Low", "High", "Medium"])
        assert field_type is FieldType.ENUM
        assert options == ["High", "Low", "Medium"]

    def test_long_text_becomes_multiline(self) -> None:
        assert infer_field_type(["x" * 200])[0] is FieldType.MULTILINE_TEXT

    def test_newlines_force_multiline(self) -> None:
        assert infer_field_type(["a\nb"])[0] is FieldType.MULTILINE_TEXT

    def test_prose_field_names_never_become_enums(self) -> None:
        """A repeated sentence in a 'reasoning' field is not a vocabulary."""
        values = ["The object appears consistent."] * 3
        for key in ("reasoning", "analysis", "notes", "description"):
            field_type, options = infer_field_type(values, key=key)
            assert field_type is not FieldType.ENUM, key
            assert options == []

    def test_sentence_like_values_never_become_enums(self) -> None:
        values = ["this has quite a few words in it indeed"] * 2
        assert infer_field_type(values, key="x")[0] is not FieldType.ENUM

    def test_high_cardinality_stays_string(self) -> None:
        assert infer_field_type([f"v{i}" for i in range(50)])[0] is FieldType.STRING

    def test_empty_values(self) -> None:
        assert infer_field_type([])[0] is FieldType.STRING
        assert infer_field_type([None, None])[0] is FieldType.STRING


class TestSchemaInference:
    def test_infers_from_the_brief_example(self, sample_records: list[dict[str, Any]]) -> None:
        schema = infer_schema_from_records(sample_records)
        types = {f.name: f.type for f in schema.fields}
        assert types["label"] is FieldType.ENUM
        assert types["authenticity"] is FieldType.ENUM
        assert types["real_score"] is FieldType.INTEGER
        assert types["checklist_reasoning"] is FieldType.OBJECT
        assert types["reasoning"] in (FieldType.STRING, FieldType.MULTILINE_TEXT)
        assert "bbox" not in types, "bbox is reserved, never a schema field"

    def test_object_value_type_is_inferred(self, sample_records: list[dict[str, Any]]) -> None:
        schema = infer_schema_from_records(sample_records)
        checklist = schema.get("checklist_reasoning")
        assert checklist is not None and checklist.value_type is FieldType.INTEGER

    def test_first_appearance_order_is_kept(self, sample_records: list[dict[str, Any]]) -> None:
        names = infer_schema_from_records(sample_records).field_names
        assert names.index("label") < names.index("real_score")

    def test_unnameable_keys_are_skipped_not_fatal(self) -> None:
        schema = infer_schema_from_records([{"good": 1, "bad key!": 2, "1bad": 3}])
        assert schema.field_names == ["good"]

    def test_non_dict_entries_are_ignored(self) -> None:
        schema = infer_schema_from_records([{"a": 1}, "junk", None, 42])  # type: ignore[list-item]
        assert schema.field_names == ["a"]


class TestSchemaMutation:
    def test_add_and_lookup(self) -> None:
        schema = DatasetSchema()
        schema.add_field(FieldDefinition(name="alpha"))
        assert schema.has("alpha") and schema.index_of("alpha") == 0

    def test_duplicate_add_raises(self) -> None:
        schema = DatasetSchema(fields=[FieldDefinition(name="alpha")])
        with pytest.raises(ValueError):
            schema.add_field(FieldDefinition(name="alpha"))

    def test_insert_at_index(self) -> None:
        schema = DatasetSchema(fields=[FieldDefinition(name="a"), FieldDefinition(name="c")])
        schema.add_field(FieldDefinition(name="b"), index=1)
        assert schema.field_names == ["a", "b", "c"]

    def test_remove(self) -> None:
        schema = DatasetSchema(fields=[FieldDefinition(name="a")])
        assert schema.remove_field("a")
        assert not schema.remove_field("a")

    def test_rename_keeps_position_and_updates_label_field(self) -> None:
        schema = DatasetSchema(
            fields=[FieldDefinition(name="a"), FieldDefinition(name="b")], label_field="a"
        )
        assert schema.rename_field("a", "z")
        assert schema.field_names == ["z", "b"]
        assert schema.label_field == "z"

    def test_rename_onto_existing_raises(self) -> None:
        schema = DatasetSchema(fields=[FieldDefinition(name="a"), FieldDefinition(name="b")])
        with pytest.raises(ValueError):
            schema.rename_field("a", "b")

    def test_move_field(self) -> None:
        schema = DatasetSchema(
            fields=[FieldDefinition(name=n) for n in ("a", "b", "c")]
        )
        assert schema.move_field("c", 0)
        assert schema.field_names == ["c", "a", "b"]

    def test_duplicates_are_dropped_on_construction(self) -> None:
        schema = DatasetSchema(
            fields=[FieldDefinition(name="a"), FieldDefinition(name="a")]
        )
        assert schema.field_names == ["a"]

    def test_build_default_fields_skips_bbox(self) -> None:
        schema = DatasetSchema(
            fields=[
                FieldDefinition(name="label", type=FieldType.ENUM, options=["A"]),
                FieldDefinition(name="box_field", type=FieldType.BBOX),
            ]
        )
        defaults = schema.build_default_fields()
        assert defaults == {"label": "A"}

    def test_unknown_field_names(self, sample_record: dict[str, Any]) -> None:
        schema = DatasetSchema(fields=[FieldDefinition(name="label")])
        unknown = schema.unknown_field_names(sample_record.keys())
        assert "real_score" in unknown
        assert "label" not in unknown
        assert "bbox" not in unknown, "reserved keys are never 'unknown'"


class TestPromptAndJsonSchema:
    def test_describe_for_prompt_mentions_every_field(self) -> None:
        text = default_schema().describe_for_prompt()
        for name in ("label", "authenticity", "confidence", "analysis"):
            assert f'"{name}"' in text
        assert "bbox" in text

    def test_json_schema_enum_constraints(self) -> None:
        schema = default_schema().to_json_schema()
        assert schema["type"] == "object"
        assert schema["properties"]["label"]["enum"] == [
            "ObjectTypeA", "ObjectTypeB", "ObjectTypeC", "Unknown"
        ]
        assert schema["properties"]["bbox"]["minItems"] == 4
        assert "label" in schema["required"]

    def test_response_schema_wraps_objects(self) -> None:
        schema = default_schema().response_json_schema()
        assert schema["properties"]["objects"]["type"] == "array"
        assert schema["required"] == ["objects"]

    def test_badge_fields_fall_back_to_label(self) -> None:
        schema = DatasetSchema(fields=[FieldDefinition(name="label")], label_field="label")
        assert schema.badge_fields() == ["label"]


class TestDefaultSchema:
    def test_shape(self) -> None:
        schema = default_schema()
        assert schema.label_field == "label"
        for name in (
            "label", "authenticity", "status", "confidence",
            "analysis", "scores", "checklist_reasoning", "tags", "notes",
        ):
            assert schema.has(name), name

    def test_enum_options_match_the_brief(self) -> None:
        schema = default_schema()
        assert schema.enum_options("authenticity") == ["Genuine", "Synthetic", "Uncertain"]
        assert schema.enum_options("confidence") == ["High", "Medium", "Low", "Zero"]
        assert schema.enum_options("status") == [
            "Exposed", "Occluded", "Camouflaged", "Unknown"
        ]

    def test_it_is_only_a_starting_point(self) -> None:
        """Every default must be removable -- nothing is load-bearing."""
        schema = default_schema()
        for name in list(schema.field_names):
            assert schema.remove_field(name)
        assert schema.field_names == []
        assert schema.build_default_fields() == {}
