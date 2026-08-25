"""Model-response parsing (spec section 33: never trust raw model JSON).

Everything here is an adversarial input test. A language model will eventually
emit each of these shapes, and none of them may crash the application or
silently corrupt an annotation.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.constants import ReviewState
from app.models.schema import default_schema

parser = pytest.importorskip("app.integrations.llama_cpp.response_parser")

parse_annotation_response = parser.parse_annotation_response


def _parse(text: str, width: int = 1000, height: int = 800) -> Any:
    return parse_annotation_response(
        text, default_schema(), image_width=width, image_height=height
    )


VALID = json.dumps(
    {
        "objects": [
            {
                "bbox": [100, 250, 400, 600],
                "label": "ObjectTypeA",
                "authenticity": "Genuine",
                "confidence": "High",
                "analysis": "A clear view of the object.",
            }
        ]
    }
)


class TestWellFormed:
    def test_basic_response(self) -> None:
        result = _parse(VALID)
        assert result.ok
        assert len(result.annotations) == 1
        annotation = result.annotations[0]
        assert annotation.bbox.to_list() == [100.0, 250.0, 400.0, 600.0]
        assert annotation.get_field("label") == "ObjectTypeA"

    def test_marked_as_ai_suggestion(self) -> None:
        """Parsed output must never look human-authored (spec 69)."""
        annotation = _parse(VALID).annotations[0]
        assert annotation.provenance.is_ai_touched
        assert not annotation.provenance.reviewed
        assert annotation.review_state is ReviewState.AI_SUGGESTED

    def test_multiple_objects(self) -> None:
        text = json.dumps(
            {
                "objects": [
                    {"bbox": [0, 0, 50, 50], "label": "ObjectTypeA"},
                    {"bbox": [60, 60, 120, 120], "label": "ObjectTypeB"},
                ]
            }
        )
        assert len(_parse(text).annotations) == 2


class TestWrapping:
    @pytest.mark.parametrize(
        "wrapper",
        [
            "{body}",
            "```json\n{body}\n```",
            "```\n{body}\n```",
            "Here is the analysis:\n{body}",
            "{body}\n\nLet me know if you need more detail.",
            "Sure!\n```json\n{body}\n```\nHope that helps.",
        ],
    )
    def test_wrappers_are_stripped(self, wrapper: str) -> None:
        result = _parse(wrapper.replace("{body}", VALID))
        assert result.ok and len(result.annotations) == 1


class TestAlternativeShapes:
    def test_bare_array(self) -> None:
        text = json.dumps([{"bbox": [0, 0, 50, 50], "label": "ObjectTypeA"}])
        assert len(_parse(text).annotations) == 1

    def test_single_object(self) -> None:
        text = json.dumps({"bbox": [0, 0, 50, 50], "label": "ObjectTypeA"})
        assert len(_parse(text).annotations) == 1

    def test_alternative_container_key(self) -> None:
        text = json.dumps({"annotations": [{"bbox": [0, 0, 50, 50], "label": "A"}]})
        result = _parse(text)
        assert len(result.annotations) == 1 or result.warnings


class TestHostileInput:
    @pytest.mark.parametrize(
        "text",
        ["", "   ", "I'm sorry, I can't help with that.", "null", "12345"],
    )
    def test_unusable_responses_report_rather_than_raise(self, text: str) -> None:
        result = _parse(text)
        assert not result.ok or not result.annotations
        assert result.warnings or not result.ok

    def test_bbox_out_of_bounds_is_clamped_with_a_warning(self) -> None:
        text = json.dumps(
            {"objects": [{"bbox": [-500, -500, 99999, 99999], "label": "ObjectTypeA"}]}
        )
        result = _parse(text, 1000, 800)
        annotation = result.annotations[0]
        assert annotation.bbox.is_within(1000, 800)
        assert result.warnings, "clamping must be reported, not silent"

    def test_bbox_as_strings(self) -> None:
        text = json.dumps({"objects": [{"bbox": ["10", "20", "30", "40"], "label": "A"}]})
        result = _parse(text)
        assert result.annotations
        assert result.annotations[0].bbox.to_list() == [10.0, 20.0, 30.0, 40.0]

    def test_bbox_with_wrong_arity_does_not_lose_the_object(self) -> None:
        text = json.dumps({"objects": [{"bbox": [1, 2, 3], "label": "ObjectTypeA"}]})
        result = _parse(text)
        assert result.annotations, "the object survives even with an unusable box"
        assert result.annotations[0].bbox is None
        assert result.warnings

    def test_one_bad_object_does_not_kill_the_batch(self) -> None:
        text = json.dumps(
            {
                "objects": [
                    {"bbox": [0, 0, 50, 50], "label": "ObjectTypeA"},
                    "this is not an object",
                    {"bbox": [60, 60, 90, 90], "label": "ObjectTypeB"},
                ]
            }
        )
        result = _parse(text)
        assert len(result.annotations) == 2
        assert result.warnings

    def test_enum_value_outside_the_schema_is_kept(self) -> None:
        """The human sees it in the diff rather than losing the suggestion."""
        text = json.dumps(
            {"objects": [{"bbox": [0, 0, 50, 50], "label": "SomethingNovel"}]}
        )
        result = _parse(text)
        assert result.annotations[0].get_field("label") == "SomethingNovel"
        assert result.warnings

    def test_case_insensitive_enum_is_normalised(self) -> None:
        text = json.dumps(
            {"objects": [{"bbox": [0, 0, 50, 50], "label": "objecttypea"}]}
        )
        result = _parse(text)
        assert result.annotations[0].get_field("label") == "ObjectTypeA"

    def test_unknown_fields_are_preserved(self) -> None:
        text = json.dumps(
            {
                "objects": [
                    {
                        "bbox": [0, 0, 50, 50],
                        "label": "ObjectTypeA",
                        "model_invented_field": 0.87,
                    }
                ]
            }
        )
        annotation = _parse(text).annotations[0]
        assert annotation.get_field("model_invented_field") == 0.87

    def test_nan_and_infinity_do_not_crash(self) -> None:
        result = _parse('{"objects": [{"bbox": [NaN, 0, 50, 50], "label": "A"}]}')
        assert isinstance(result.warnings, list)

    def test_deeply_nested_payload(self) -> None:
        text = json.dumps(
            {
                "objects": [
                    {
                        "bbox": [0, 0, 50, 50],
                        "label": "ObjectTypeA",
                        "checklist_reasoning": {"q1_feature_a": 1, "q2_feature_b": 0},
                        "scores": {"class_a_score": 0.9},
                    }
                ]
            }
        )
        annotation = _parse(text).annotations[0]
        assert annotation.get_field("checklist_reasoning.q1_feature_a") == 1
        assert annotation.get_field("scores.class_a_score") == 0.9

    def test_no_code_is_executed(self) -> None:
        """Model output is data, never evaluated."""
        text = json.dumps(
            {
                "objects": [
                    {
                        "bbox": [0, 0, 50, 50],
                        "label": "ObjectTypeA",
                        "analysis": "__import__('os').system('echo pwned')",
                    }
                ]
            }
        )
        annotation = _parse(text).annotations[0]
        assert annotation.get_field("analysis") == "__import__('os').system('echo pwned')"

    def test_huge_object_count_is_handled(self) -> None:
        text = json.dumps(
            {"objects": [{"bbox": [0, 0, 10, 10], "label": "ObjectTypeA"}] * 500}
        )
        result = _parse(text)
        assert len(result.annotations) == 500


class TestConsistencyResponse:
    def test_parses_issue_list(self) -> None:
        if not hasattr(parser, "parse_consistency_response"):
            pytest.skip("parse_consistency_response not implemented")
        text = json.dumps(
            {
                "issues": [
                    {
                        "object_index": 0,
                        "field": "confidence",
                        "severity": "warning",
                        "message": "confidence disagrees with the scores",
                    }
                ]
            }
        )
        issues = parser.parse_consistency_response(text)
        assert len(issues) == 1
        assert issues[0]["field"] == "confidence"

    def test_prose_answer_is_surfaced_not_discarded(self) -> None:
        """A model that replies in prose still told the user something.

        The audit degrades to a single INFO row carrying the text, rather than
        silently returning nothing and looking like a clean bill of health.
        """
        if not hasattr(parser, "parse_consistency_response"):
            pytest.skip("parse_consistency_response not implemented")
        issues = parser.parse_consistency_response("The annotation looks consistent.")
        assert len(issues) == 1
        assert issues[0]["severity"].value == "info"
        assert "consistent" in issues[0]["message"]

    def test_empty_response_still_returns_a_row(self) -> None:
        if not hasattr(parser, "parse_consistency_response"):
            pytest.skip("parse_consistency_response not implemented")
        issues = parser.parse_consistency_response("")
        assert len(issues) == 1 and issues[0]["severity"].value == "info"
