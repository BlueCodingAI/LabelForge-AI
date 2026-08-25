"""Values pre-set before drawing, applied to each new box.

Without this every new box starts on the schema's defaults and has to be
corrected by hand. When a run of boxes shares most of its metadata -- the
normal case -- setting the values once turns each new annotation into a drag.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.models.annotation import BBox


class TestServiceDefaults:
    def test_starts_empty(self, populated_service: Any) -> None:
        assert populated_service.new_annotation_defaults == {}

    def test_set_and_read(self, populated_service: Any) -> None:
        service = populated_service
        service.set_new_annotation_default("label", "ObjectTypeC")
        assert service.new_annotation_defaults == {"label": "ObjectTypeC"}

    def test_setting_none_removes_the_preset(self, populated_service: Any) -> None:
        service = populated_service
        service.set_new_annotation_default("label", "ObjectTypeC")
        service.set_new_annotation_default("label", None)
        assert "label" not in service.new_annotation_defaults

    def test_empty_string_removes_the_preset(self, populated_service: Any) -> None:
        service = populated_service
        service.set_new_annotation_default("notes", "x")
        service.set_new_annotation_default("notes", "")
        assert "notes" not in service.new_annotation_defaults

    def test_change_is_signalled(self, populated_service: Any) -> None:
        service = populated_service
        seen: list[Any] = []
        service.newAnnotationDefaultsChanged.connect(seen.append)
        service.set_new_annotation_default("label", "ObjectTypeB")
        assert seen and seen[-1] == {"label": "ObjectTypeB"}

    def test_reading_returns_a_copy(self, populated_service: Any) -> None:
        """Callers must not be able to mutate the stored defaults by accident."""
        service = populated_service
        service.set_new_annotation_default("label", "ObjectTypeB")
        snapshot = service.new_annotation_defaults
        snapshot["label"] = "tampered"
        assert service.new_annotation_defaults["label"] == "ObjectTypeB"


class TestAppliedToNewAnnotations:
    def test_new_box_inherits_the_presets(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        service.set_new_annotation_default("label", "ObjectTypeC")
        service.set_new_annotation_default("confidence", "High")

        annotation = service.create_annotation(BBox(x1=10, y1=10, x2=110, y2=110))
        assert annotation is not None
        assert annotation.get_field("label") == "ObjectTypeC"
        assert annotation.get_field("confidence") == "High"

    def test_unset_fields_fall_back_to_the_schema(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        service.set_new_annotation_default("label", "ObjectTypeC")

        annotation = service.create_annotation(BBox(x1=10, y1=10, x2=110, y2=110))
        schema_default = service.schema.get("status").default_value()
        assert annotation.get_field("status") == schema_default

    def test_presets_apply_to_every_subsequent_box(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        service.set_new_annotation_default("label", "ObjectTypeC")

        for index in range(3):
            offset = index * 120
            annotation = service.create_annotation(
                BBox(x1=10 + offset, y1=10, x2=110 + offset, y2=110)
            )
            assert annotation.get_field("label") == "ObjectTypeC"

    def test_explicit_fields_still_win(self, populated_service: Any) -> None:
        """A caller passing fields directly is not overridden by the presets."""
        service = populated_service
        service.set_current_index(0)
        service.set_new_annotation_default("label", "ObjectTypeC")
        annotation = service.create_annotation(
            BBox(x1=10, y1=10, x2=110, y2=110), fields={"label": "Explicit"}
        )
        assert annotation.get_field("label") == "Explicit"

    def test_clearing_restores_schema_defaults(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        service.set_new_annotation_default("label", "ObjectTypeC")
        service.clear_new_annotation_defaults()

        annotation = service.create_annotation(BBox(x1=10, y1=10, x2=110, y2=110))
        assert annotation.get_field("label") == service.schema.get("label").default_value()

    def test_nested_paths_are_supported(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        service.set_new_annotation_default("checklist_reasoning.q1_feature_a", 1)
        annotation = service.create_annotation(BBox(x1=10, y1=10, x2=110, y2=110))
        assert annotation.get_field("checklist_reasoning.q1_feature_a") == 1


class TestAdoptFromExisting:
    def test_copies_the_selected_object_values(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        source = service.current_image.annotations[0]

        copied = service.adopt_defaults_from(source.id)
        assert copied > 0
        assert service.new_annotation_defaults["label"] == source.get_field("label")

    def test_copied_values_are_deep_copies(self, populated_service: Any) -> None:
        """Editing the source object afterwards must not change the defaults."""
        service = populated_service
        service.set_current_index(0)
        source = service.current_image.annotations[0]
        service.adopt_defaults_from(source.id)

        before = service.new_annotation_defaults["checklist_reasoning"]
        service.set_field(source.id, "checklist_reasoning.q1_feature_a", 99)
        assert service.new_annotation_defaults["checklist_reasoning"] == before

    def test_nested_structures_are_not_aliased(self, populated_service: Any) -> None:
        service = populated_service
        service.set_current_index(0)
        source = service.current_image.annotations[0]
        service.adopt_defaults_from(source.id)

        annotation = service.create_annotation(BBox(x1=10, y1=10, x2=110, y2=110))
        annotation.set_field("checklist_reasoning.q1_feature_a", 42)
        assert source.get_field("checklist_reasoning.q1_feature_a") != 42

    def test_unknown_annotation_is_a_no_op(self, populated_service: Any) -> None:
        assert populated_service.adopt_defaults_from("does-not-exist") == 0


class TestPersistence:
    def test_defaults_survive_save_and_load(
        self, qapp: Any, populated_service: Any, tmp_path: Any
    ) -> None:
        from app.services.project_service import ProjectService
        from app.settings import Settings

        service = populated_service
        service.set_new_annotation_default("label", "ObjectTypeB")
        service.set_new_annotation_default("confidence", "Low")

        project_service = ProjectService(Settings.instance())
        path = tmp_path / "p.lfproj"
        project_service.save(service.project, path)
        loaded = project_service.load(path)

        assert loaded.ui_state.new_annotation_defaults == {
            "label": "ObjectTypeB",
            "confidence": "Low",
        }

    def test_a_project_without_defaults_still_loads(self) -> None:
        from app.models.project import UIState

        state = UIState.model_validate({"workspace_mode": "annotate"})
        assert state.new_annotation_defaults == {}


class TestInspectorIntegration:
    def test_form_tab_swaps_to_defaults_when_nothing_is_selected(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        from app.ui.panels.inspector import InspectorPanel

        service = populated_service
        service.set_current_index(0)
        panel = InspectorPanel(service, theme.tokens)
        try:
            service.select_annotation(None)
            assert panel._form_stack.currentWidget() is panel._defaults_form
            assert panel._tabs.tabText(0) == "Defaults"

            annotation = service.current_image.annotations[0]
            service.select_annotation(annotation.id)
            assert panel._form_stack.currentWidget() is panel._form
            assert panel._tabs.tabText(0) == "Form"
        finally:
            panel.close()

    def test_editing_the_defaults_form_updates_the_service(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        from app.ui.panels.inspector import InspectorPanel

        service = populated_service
        service.set_current_index(0)
        panel = InspectorPanel(service, theme.tokens)
        try:
            service.select_annotation(None)
            panel._defaults_form._on_edited("label", "ObjectTypeC")
            assert service.new_annotation_defaults["label"] == "ObjectTypeC"
        finally:
            panel.close()

    def test_loading_the_defaults_form_does_not_write_back(
        self, qapp: Any, populated_service: Any, theme: Any
    ) -> None:
        """Rendering the form must not itself create presets."""
        from app.ui.panels.inspector import InspectorPanel

        service = populated_service
        service.set_current_index(0)
        panel = InspectorPanel(service, theme.tokens)
        try:
            service.select_annotation(None)
            panel._defaults_form.rebuild()
            assert service.new_annotation_defaults == {}
        finally:
            panel.close()
