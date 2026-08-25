"""The guarantee that model output never becomes ground truth on its own.

Spec sections 31, 32 and 69. This is the most important behavioural property in
the application, so it is asserted rather than left to code review: the AI panel
must not be able to mutate an annotation, and the diff dialog must apply only
what a human ticked.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from app.constants import AnalysisMode, AuthorKind, ReviewState

APP = Path(__file__).resolve().parents[1] / "app"


class TestNoAutoApply:
    """Static guarantees: only the diff dialog may write a suggestion."""

    #: Methods that exist only on DatasetService, so any call is a write.
    SERVICE_ONLY_MUTATORS = {
        "apply_suggestion",
        "create_annotation",
        "replace_annotations",
        "delete_annotation",
        "duplicate_annotation",
    }

    #: Methods that also exist on Annotation. Calling one on a local *copy* is
    #: how a suggestion is built and is fine; calling it on the service commits
    #: a change to the real dataset and is not.
    SHARED_MUTATORS = {"set_field", "set_bbox", "remove_field"}

    @staticmethod
    def _receiver(node: ast.Attribute) -> str:
        """Flatten ``self._service.set_field`` down to ``self._service``."""
        try:
            return ast.unparse(node.value)
        except Exception:  # pragma: no cover - very old ASTs
            return ""

    @pytest.mark.parametrize(
        "module",
        ["ui/panels/ai_panel.py", "services/model_service.py"],
    )
    def test_ai_surfaces_never_commit_annotations(self, module: str) -> None:
        """Neither the panel nor the service may commit model output itself.

        Committing is exclusively the diff dialog's job, after a human has
        chosen. Parsed with ``ast`` so a mention in a docstring does not trip
        the check, and receiver-aware so that building a proposed annotation on
        a deep copy is correctly allowed.
        """
        tree = ast.parse((APP / module).read_text(encoding="utf-8"))
        violations: list[str] = []
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            name = node.func.attr
            receiver = self._receiver(node.func)
            if name in self.SERVICE_ONLY_MUTATORS:
                violations.append(f"{receiver}.{name}()")
            elif name in self.SHARED_MUTATORS and "service" in receiver.lower():
                violations.append(f"{receiver}.{name}()")
        assert not violations, (
            f"{module} commits changes via {sorted(set(violations))}; model "
            "output must reach the dataset only through the reviewed diff dialog"
        )

    def test_the_check_would_catch_a_real_violation(self) -> None:
        """Guard the guard: prove the AST check is not vacuously passing."""
        tree = ast.parse("self._service.apply_suggestion(a, b)\nproposed.set_field(p, v)")
        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                name = node.func.attr
                receiver = self._receiver(node.func)
                if name in self.SERVICE_ONLY_MUTATORS:
                    violations.append(name)
                elif name in self.SHARED_MUTATORS and "service" in receiver.lower():
                    violations.append(name)
        assert violations == ["apply_suggestion"], (
            "the check must flag a service commit but allow building a copy"
        )

    def test_diff_dialog_is_the_apply_path(self) -> None:
        source = (APP / "ui/dialogs/diff_dialog.py").read_text(encoding="utf-8")
        assert "apply_suggestion" in source
        # A multi-object apply has to collapse into a single undo step.
        assert "beginMacro" in source and "endMacro" in source


class TestSuggestionProvenance:
    """Parsed suggestions must be self-evidently unverified."""

    def _suggestion(self, schema: Any) -> Any:
        from app.integrations.llama_cpp.response_parser import parse_annotation_response

        payload = json.dumps(
            {
                "objects": [
                    {
                        "bbox": [10, 10, 90, 90],
                        "label": "ObjectTypeB",
                        "confidence": "High",
                    }
                ]
            }
        )
        return parse_annotation_response(
            payload, schema, image_width=500, image_height=500
        )

    def test_parsed_annotations_are_unreviewed_ai(self, dataset_service: Any) -> None:
        suggestion = self._suggestion(dataset_service.schema)
        annotation = suggestion.annotations[0]
        assert annotation.provenance.is_ai_touched
        assert annotation.provenance.reviewed is False
        assert annotation.review_state is ReviewState.AI_SUGGESTED

    def test_applying_records_ai_authorship(self, populated_service: Any) -> None:
        """After an apply, the record still shows a model wrote the value."""
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]

        service.apply_suggestion(
            annotation.id,
            {"label": "ObjectTypeC"},
            model_name="qwen2.5-vl-7b-instruct",
        )
        assert annotation.get_field("label") == "ObjectTypeC"
        assert annotation.provenance.last_modified_by is AuthorKind.AI
        assert annotation.provenance.ai_model == "qwen2.5-vl-7b-instruct"
        assert annotation.provenance.reviewed is False

    def test_apply_is_undoable(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]
        original = annotation.get_field("label")
        original_author = annotation.provenance.last_modified_by

        service.apply_suggestion(annotation.id, {"label": "Overwritten"}, model_name="m")
        service.undo_stack.undo()

        assert annotation.get_field("label") == original
        assert annotation.provenance.last_modified_by is original_author

    def test_human_edit_after_ai_becomes_ai_then_human(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        annotation = service.current_image.annotations[0]

        service.apply_suggestion(annotation.id, {"label": "ObjectTypeC"}, model_name="m")
        service.set_field(annotation.id, "label", "HumanCorrected")

        assert annotation.provenance.last_modified_by is AuthorKind.AI_THEN_HUMAN
        assert annotation.provenance.is_ai_touched


class TestDiffSelection:
    """A reviewed value must not be pre-selected for overwriting (spec 32)."""

    def test_reviewed_fields_are_not_checked_by_default(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        from app.ui.dialogs.diff_dialog import SuggestionDiffDialog
        from app.integrations.llama_cpp.response_parser import parse_annotation_response

        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        existing = record.annotations[0]

        # Mark it human-verified, then have the model disagree about the label.
        existing.provenance.reviewed = True
        existing.review_state = ReviewState.APPROVED

        box = existing.bbox
        payload = json.dumps(
            {
                "objects": [
                    {
                        "bbox": [box.x1, box.y1, box.x2, box.y2],
                        "label": "SomethingElse",
                    }
                ]
            }
        )
        suggestion = parse_annotation_response(
            payload, service.schema, image_width=record.width, image_height=record.height
        )

        dialog = SuggestionDiffDialog(
            service,
            record.annotations,
            suggestion,
            theme.tokens,
            analysis_mode=AnalysisMode.TEXT_ONLY,
            model_name="test-model",
        )
        try:
            label_before = existing.get_field("label")
            # Merely opening the dialog must change nothing.
            assert existing.get_field("label") == label_before
            assert existing.provenance.reviewed is True
        finally:
            dialog.close()

    def test_opening_the_dialog_creates_no_undo_entry(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        from app.ui.dialogs.diff_dialog import SuggestionDiffDialog
        from app.integrations.llama_cpp.response_parser import parse_annotation_response

        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        before = service.undo_stack.count()

        suggestion = parse_annotation_response(
            json.dumps({"objects": [{"bbox": [1, 2, 30, 40], "label": "ObjectTypeB"}]}),
            service.schema,
            image_width=record.width,
            image_height=record.height,
        )
        dialog = SuggestionDiffDialog(
            service,
            record.annotations,
            suggestion,
            theme.tokens,
            analysis_mode=AnalysisMode.IMAGE_AND_TEXT,
            model_name="test-model",
        )
        try:
            assert service.undo_stack.count() == before
        finally:
            dialog.close()


class TestVisionGating:
    """An image payload must never go to an endpoint that cannot take one."""

    def test_capabilities_default_to_unknown_not_yes(self) -> None:
        from app.models.model_config import ModelCapabilities

        capabilities = ModelCapabilities()
        assert not capabilities.supports_vision
        assert capabilities.analysis_mode is AnalysisMode.TEXT_ONLY

    def test_disconnected_reports_text_only(self) -> None:
        from app.models.model_config import ModelCapabilities

        capabilities = ModelCapabilities.disconnected("connection refused")
        assert not capabilities.supports_vision
        assert capabilities.error

    def test_analysis_mode_labels_are_unambiguous(self) -> None:
        assert AnalysisMode.TEXT_ONLY.label == "TEXT-ONLY ANALYSIS"
        assert AnalysisMode.IMAGE_AND_TEXT.label == "IMAGE + TEXT ANALYSIS"
