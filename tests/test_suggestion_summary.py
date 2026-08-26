"""Deciding whether an AI suggestion is worth showing a review dialog for.

A model that simply agreed with the stored annotation has nothing a human can
accept or reject. Opening a modal whose Apply buttons are both disabled costs a
click and teaches the user to dismiss review dialogs without reading them,
which is the opposite of what the review step is for.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.constants import AnalysisMode
from app.models.annotation import Annotation, BBox


def _result(record: Any, **overrides: Any) -> Any:
    """A real AnalysisResult, so these tests pin the actual contract."""
    from app.services.model_service import AnalysisResult

    values = dict(
        request_id="r1",
        image_id=record.id,
        ok=True,
        analysis_mode=AnalysisMode.TEXT_ONLY,
        suggestion=None,
        image_name=record.file_name,
        model_name="test-model",
        template_name="Test template",
    )
    values.update(overrides)
    return AnalysisResult(**values)


def _suggestion(annotations: list[Annotation], warnings: list[str] | None = None) -> Any:
    from app.integrations.llama_cpp.response_parser import ParsedSuggestion

    return ParsedSuggestion(
        annotations=annotations, warnings=list(warnings or []), raw={}, ok=True
    )


@pytest.fixture
def diff(qapp: Any) -> Any:
    from app.ui.dialogs import diff_dialog

    return diff_dialog


def _annotation(box: tuple[float, float, float, float], **fields: Any) -> Annotation:
    return Annotation(bbox=BBox.from_sequence(list(box)), fields=fields)


class TestSummary:
    def test_identical_suggestion_is_not_actionable(self, diff: Any) -> None:
        existing = _annotation((10, 10, 110, 110), label="Human1", confidence="High")
        suggested = Annotation(
            id=existing.id,
            bbox=existing.bbox.model_copy(deep=True),
            fields=dict(existing.fields),
        )
        summary = diff.summarise_suggestion([existing], [suggested])

        assert summary.objects == 1
        assert summary.matched == 1
        assert summary.new_objects == 0
        assert summary.changed_rows == 0
        assert not summary.is_actionable
        assert "agreed" in summary.describe()

    def test_a_changed_field_is_actionable(self, diff: Any) -> None:
        existing = _annotation((10, 10, 110, 110), label="Human1", confidence="High")
        suggested = Annotation(
            id=existing.id,
            bbox=existing.bbox.model_copy(deep=True),
            fields={"label": "Human1", "confidence": "Low"},
        )
        summary = diff.summarise_suggestion([existing], [suggested])
        assert summary.changed_rows == 1
        assert summary.is_actionable

    def test_a_moved_box_is_actionable(self, diff: Any) -> None:
        existing = _annotation((10, 10, 110, 110), label="Human1")
        suggested = Annotation(
            id=existing.id,
            bbox=BBox(x1=40, y1=40, x2=140, y2=140),
            fields={"label": "Human1"},
        )
        summary = diff.summarise_suggestion([existing], [suggested])
        assert summary.is_actionable

    def test_a_new_object_is_actionable(self, diff: Any) -> None:
        existing = _annotation((10, 10, 110, 110), label="Human1")
        suggested = _annotation((500, 500, 600, 600), label="Human2")
        summary = diff.summarise_suggestion([existing], [suggested])
        assert summary.new_objects == 1
        assert summary.is_actionable
        assert "new object" in summary.describe()

    def test_nothing_suggested(self, diff: Any) -> None:
        summary = diff.summarise_suggestion([_annotation((0, 0, 10, 10))], [])
        assert summary.objects == 0
        assert not summary.is_actionable
        assert summary.describe() == "nothing to review"

    def test_sub_pixel_box_jitter_does_not_count(self, diff: Any) -> None:
        """A box that moved by a rounding error is not a change worth a dialog."""
        existing = _annotation((10, 10, 110, 110), label="Human1")
        suggested = Annotation(
            id=existing.id,
            bbox=BBox(x1=10.2, y1=10.1, x2=110.1, y2=110.2),
            fields={"label": "Human1"},
        )
        summary = diff.summarise_suggestion([existing], [suggested])
        assert not summary.is_actionable

    def test_summary_agrees_with_the_dialog(self, diff: Any, populated_service: Any, theme: Any) -> None:
        """The count must never disagree with what the dialog would render.

        Both go through ``pair_suggestions`` + ``build_rows``; this pins that
        they stay in step.
        """
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        existing = record.annotations[0]

        suggested = Annotation(
            id=existing.id,
            bbox=existing.bbox.model_copy(deep=True),
            fields={**existing.fields, "label": "SomethingDifferent"},
        )

        summary = diff.summarise_suggestion(record.annotations, [suggested])
        dialog = diff.SuggestionDiffDialog(
            service,
            list(record.annotations),
            _suggestion([suggested]),
            theme.tokens,
            analysis_mode=AnalysisMode.TEXT_ONLY,
            model_name="test",
        )
        try:
            rendered = sum(len(d.rows) for d in dialog._objects)
            assert rendered == summary.changed_rows
        finally:
            dialog.close()


class TestPanelSkipsEmptyReviews:
    def _panel(self, service: Any, theme: Any) -> Any:
        from app.services.model_service import ModelService
        from app.ui.panels.ai_panel import AIPanel

        return AIPanel(service, ModelService(), theme.tokens)

    def test_no_dialog_when_the_model_agrees(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        existing = record.annotations[0]

        panel = self._panel(service, theme)
        try:
            suggested = Annotation(
                id=existing.id,
                bbox=existing.bbox.model_copy(deep=True),
                fields=dict(existing.fields),
            )

            shown = panel._open_review(_result(record), _suggestion([suggested]))
            assert shown is False, "an inert dialog must not be opened"
            assert panel._review_dialog is None
        finally:
            panel.close()

    def test_parser_warnings_are_still_surfaced(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        """A clamped box matters even when no field changed."""
        service = populated_service
        service.set_current_index(0)
        record = service.current_image
        existing = record.annotations[0]

        panel = self._panel(service, theme)
        messages: list[str] = []
        service.statusMessage.connect(lambda text, _sev: messages.append(text))
        try:
            suggested = Annotation(
                id=existing.id,
                bbox=existing.bbox.model_copy(deep=True),
                fields=dict(existing.fields),
            )

            panel._open_review(
                _result(record),
                _suggestion(
                    [suggested], ["bbox fell outside the image and was clamped"]
                ),
            )
            assert messages, "the skip must still report something"
            assert any("clamped" in text for text in messages)
        finally:
            panel.close()
