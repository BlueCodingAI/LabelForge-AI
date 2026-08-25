"""Widget styles and typed sub-fields (the inspector's field-editing surface).

Presentation is data here, exactly like the schema itself: a choice list can be
drawn as a drop-down, radio buttons or a segmented row, and switching between
them must never change the stored value.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.constants import FieldType, WidgetStyle
from app.models.schema import DatasetSchema, FieldDefinition


# ---------------------------------------------------------------------------
# Model level (no Qt)
# ---------------------------------------------------------------------------


class TestWidgetStyleResolution:
    def test_auto_keeps_the_dropdown_for_enums(self) -> None:
        """Adding widget styles must not restyle existing projects.

        Radio and segmented are opt-in per field; ``AUTO`` stays on the
        drop-down that every schema written before styles existed rendered as.
        """
        for options in (["A", "B"], ["A", "B", "C"], [f"v{i}" for i in range(12)]):
            field = FieldDefinition(name="f", type=FieldType.ENUM, options=options)
            assert field.resolved_widget() is WidgetStyle.DROPDOWN

    def test_explicit_style_wins(self) -> None:
        field = FieldDefinition(
            name="f", type=FieldType.ENUM, options=["A", "B"], widget=WidgetStyle.SEGMENTED
        )
        assert field.resolved_widget() is WidgetStyle.SEGMENTED

    def test_a_style_that_makes_no_sense_for_the_type_is_ignored(self) -> None:
        """A stale style from an older project must not produce a broken form."""
        field = FieldDefinition(
            name="f", type=FieldType.BOOLEAN, widget=WidgetStyle.SEGMENTED
        )
        assert field.resolved_widget() is WidgetStyle.CHECKBOX

    def test_numeric_auto_uses_slider_only_when_bounded(self) -> None:
        unbounded = FieldDefinition(name="f", type=FieldType.FLOAT)
        assert unbounded.resolved_widget() is WidgetStyle.SPINBOX
        bounded = FieldDefinition(name="f", type=FieldType.FLOAT, minimum=0, maximum=1)
        assert bounded.resolved_widget() is WidgetStyle.SLIDER

    def test_object_auto_depends_on_sub_fields(self) -> None:
        flat = FieldDefinition(name="f", type=FieldType.OBJECT)
        assert flat.resolved_widget() is WidgetStyle.KEY_VALUE_TABLE
        shaped = FieldDefinition(
            name="f",
            type=FieldType.OBJECT,
            children=[FieldDefinition(name="a", type=FieldType.BOOLEAN)],
        )
        assert shaped.resolved_widget() is WidgetStyle.SUB_FIELDS

    @pytest.mark.parametrize("field_type", list(FieldType))
    def test_every_type_offers_at_least_auto(self, field_type: FieldType) -> None:
        styles = WidgetStyle.for_type(field_type)
        assert WidgetStyle.AUTO in styles

    def test_every_style_has_a_label_and_hint(self) -> None:
        for style in WidgetStyle:
            assert style.label and style.hint


class TestSubFields:
    def test_default_value_seeds_every_child(self) -> None:
        field = FieldDefinition(
            name="checklist",
            type=FieldType.OBJECT,
            children=[
                FieldDefinition(name="q1", type=FieldType.BOOLEAN),
                FieldDefinition(name="q2", type=FieldType.INTEGER),
                FieldDefinition(name="q3", type=FieldType.ENUM, options=["Yes", "No"]),
            ],
        )
        assert field.default_value() == {"q1": False, "q2": 0, "q3": "Yes"}

    def test_flat_object_still_defaults_to_empty(self) -> None:
        assert FieldDefinition(name="scores", type=FieldType.OBJECT).default_value() == {}

    def test_child_lookup(self) -> None:
        field = FieldDefinition(
            name="o",
            type=FieldType.OBJECT,
            children=[FieldDefinition(name="a", type=FieldType.STRING)],
        )
        assert field.child("a") is not None
        assert field.child("missing") is None
        assert field.has_sub_fields

    def test_prompt_description_lists_sub_fields(self) -> None:
        """The model needs to know the object's shape, not just its type."""
        field = FieldDefinition(
            name="checklist",
            type=FieldType.OBJECT,
            children=[
                FieldDefinition(name="edges", type=FieldType.BOOLEAN),
                FieldDefinition(name="light", type=FieldType.ENUM, options=["Even"]),
            ],
        )
        hint = field.json_type_hint()
        assert "edges" in hint and "light" in hint

    def test_nested_children_survive_serialisation(self) -> None:
        schema = DatasetSchema(
            fields=[
                FieldDefinition(
                    name="checklist",
                    type=FieldType.OBJECT,
                    widget=WidgetStyle.SUB_FIELDS,
                    children=[
                        FieldDefinition(
                            name="q1",
                            type=FieldType.ENUM,
                            options=["Yes", "No"],
                            widget=WidgetStyle.SEGMENTED,
                        )
                    ],
                )
            ]
        )
        restored = DatasetSchema.model_validate(schema.model_dump(mode="json"))
        field = restored.get("checklist")
        assert field is not None
        assert field.widget is WidgetStyle.SUB_FIELDS
        assert field.children[0].widget is WidgetStyle.SEGMENTED
        assert field.children[0].options == ["Yes", "No"]


class TestBackwardCompatibility:
    def test_a_schema_without_widget_or_children_loads(self) -> None:
        """Projects written before widget styles existed must still open."""
        legacy = {
            "version": 1,
            "name": "legacy",
            "label_field": "label",
            "fields": [
                {"name": "label", "type": "enum", "options": ["A", "B"], "required": True},
                {"name": "scores", "type": "object", "value_type": "float"},
            ],
        }
        schema = DatasetSchema.model_validate(legacy)
        assert schema.get("label").widget is WidgetStyle.AUTO
        assert schema.get("scores").children == []
        assert schema.get("scores").resolved_widget() is WidgetStyle.KEY_VALUE_TABLE


# ---------------------------------------------------------------------------
# Widget level (needs Qt)
# ---------------------------------------------------------------------------


@pytest.fixture
def editors(qapp: Any) -> Any:
    from app.ui.widgets import field_editors

    return field_editors


class TestEditorDispatch:
    @pytest.mark.parametrize(
        "field_type,style,expected",
        [
            (FieldType.ENUM, WidgetStyle.DROPDOWN, "EnumFieldEditor"),
            (FieldType.ENUM, WidgetStyle.RADIO, "RadioFieldEditor"),
            (FieldType.ENUM, WidgetStyle.SEGMENTED, "SegmentedFieldEditor"),
            (FieldType.BOOLEAN, WidgetStyle.CHECKBOX, "BooleanFieldEditor"),
            (FieldType.BOOLEAN, WidgetStyle.TOGGLE_BUTTONS, "ToggleFieldEditor"),
            (FieldType.STRING, WidgetStyle.LINE, "StringFieldEditor"),
            (FieldType.STRING, WidgetStyle.MULTILINE, "MultilineFieldEditor"),
            (FieldType.LIST, WidgetStyle.TAGS, "TagsFieldEditor"),
            (FieldType.LIST, WidgetStyle.COMMA_LIST, "ListFieldEditor"),
            (FieldType.OBJECT, WidgetStyle.KEY_VALUE_TABLE, "ObjectFieldEditor"),
        ],
    )
    def test_style_selects_the_editor(
        self, editors: Any, field_type: FieldType, style: WidgetStyle, expected: str
    ) -> None:
        definition = FieldDefinition(
            name="f", type=field_type, options=["A", "B"], widget=style
        )
        assert type(editors.create_field_editor(definition)).__name__ == expected

    def test_slider_for_a_bounded_number(self, editors: Any) -> None:
        definition = FieldDefinition(
            name="f", type=FieldType.FLOAT, minimum=0, maximum=1, widget=WidgetStyle.SLIDER
        )
        assert type(editors.create_field_editor(definition)).__name__ == "SliderFieldEditor"


class TestRadioEditor:
    def _editor(self, editors: Any, **kwargs: Any) -> Any:
        definition = FieldDefinition(
            name="f", type=FieldType.ENUM, options=["A", "B", "C"],
            widget=WidgetStyle.RADIO, **kwargs,
        )
        return editors.RadioFieldEditor(definition)

    def test_round_trip(self, editors: Any) -> None:
        editor = self._editor(editors)
        editor.set_value("B")
        assert editor.value() == "B"

    def test_loading_does_not_emit(self, editors: Any) -> None:
        editor = self._editor(editors)
        seen: list[Any] = []
        editor.valueEdited.connect(lambda p, v: seen.append(v))
        editor.set_value("A")
        assert seen == []

    def test_clicking_emits(self, editors: Any) -> None:
        editor = self._editor(editors)
        seen: list[Any] = []
        editor.valueEdited.connect(lambda p, v: seen.append(v))
        editor._buttons["C"].setChecked(True)
        assert seen == ["C"]

    def test_unknown_value_is_kept_and_flagged(self, editors: Any) -> None:
        """An imported value outside the choice list must not be snapped away."""
        editor = self._editor(editors)
        editor.set_value("NotAChoice")
        assert editor.value() == "NotAChoice"
        assert editor._extra_label.isVisibleTo(editor)

    def test_optional_field_offers_not_set(self, editors: Any) -> None:
        editor = self._editor(editors)
        assert "— not set —" in editor._buttons
        editor.set_value(None)
        assert editor.value() is None

    def test_required_field_has_no_blank_option(self, editors: Any) -> None:
        editor = self._editor(editors, required=True)
        assert "— not set —" not in editor._buttons


class TestSegmentedAndToggle:
    def test_segmented_round_trip(self, editors: Any) -> None:
        definition = FieldDefinition(
            name="f", type=FieldType.ENUM, options=["Low", "High"],
            widget=WidgetStyle.SEGMENTED,
        )
        editor = editors.SegmentedFieldEditor(definition)
        editor.set_value("High")
        assert editor.value() == "High"
        seen: list[Any] = []
        editor.valueEdited.connect(lambda p, v: seen.append(v))
        editor._on_clicked("Low")
        assert seen == ["Low"]

    def test_toggle_round_trip(self, editors: Any) -> None:
        editor = editors.ToggleFieldEditor(
            FieldDefinition(name="f", type=FieldType.BOOLEAN, widget=WidgetStyle.TOGGLE_BUTTONS)
        )
        editor.set_value(True)
        assert editor.value() is True
        seen: list[Any] = []
        editor.valueEdited.connect(lambda p, v: seen.append(v))
        editor._on_clicked(False)
        assert seen == [False]

    def test_toggle_distinguishes_unset_from_false(self, editors: Any) -> None:
        editor = editors.ToggleFieldEditor(
            FieldDefinition(name="f", type=FieldType.BOOLEAN, widget=WidgetStyle.TOGGLE_BUTTONS)
        )
        editor.set_value(None)
        assert editor.value() is None
        assert not any(b.isChecked() for b in editor._buttons.values())


class TestSliderEditor:
    def test_clamps_and_round_trips(self, editors: Any) -> None:
        editor = editors.SliderFieldEditor(
            FieldDefinition(
                name="f", type=FieldType.FLOAT, minimum=0.0, maximum=1.0,
                widget=WidgetStyle.SLIDER,
            )
        )
        editor.set_value(0.5)
        assert editor.value() == pytest.approx(0.5, abs=0.01)
        editor.set_value(99.0)
        assert editor.value() <= 1.0
        editor.set_value(-99.0)
        assert editor.value() >= 0.0

    def test_integer_slider_returns_ints(self, editors: Any) -> None:
        editor = editors.SliderFieldEditor(
            FieldDefinition(
                name="f", type=FieldType.INTEGER, minimum=0, maximum=10,
                widget=WidgetStyle.SLIDER,
            )
        )
        editor.set_value(7)
        assert editor.value() == 7 and isinstance(editor.value(), int)


class TestTagsEditor:
    def _editor(self, editors: Any) -> Any:
        return editors.TagsFieldEditor(
            FieldDefinition(name="tags", type=FieldType.LIST, widget=WidgetStyle.TAGS)
        )

    def test_add_and_remove(self, editors: Any) -> None:
        editor = self._editor(editors)
        editor.set_value(["a"])
        editor._entry.setText("b, c")
        editor._add_from_entry()
        assert editor.value() == ["a", "b", "c"]
        editor._remove(1)
        assert editor.value() == ["a", "c"]

    def test_duplicates_are_ignored(self, editors: Any) -> None:
        editor = self._editor(editors)
        editor.set_value(["a"])
        editor._entry.setText("a")
        editor._add_from_entry()
        assert editor.value() == ["a"]

    def test_structured_list_is_read_only_not_destroyed(self, editors: Any) -> None:
        editor = self._editor(editors)
        payload = [{"x": 1}, {"y": 2}]
        editor.set_value(payload)
        assert editor.value() == payload
        assert not editor._entry.isEnabled()


class TestSubFieldsEditor:
    def _definition(self) -> FieldDefinition:
        return FieldDefinition(
            name="inspection",
            type=FieldType.OBJECT,
            widget=WidgetStyle.SUB_FIELDS,
            children=[
                FieldDefinition(name="edges_ok", type=FieldType.BOOLEAN),
                FieldDefinition(
                    name="lighting", type=FieldType.ENUM, options=["Even", "Harsh"]
                ),
                FieldDefinition(name="note", type=FieldType.STRING),
            ],
        )

    def test_children_get_their_own_editors(self, editors: Any) -> None:
        editor = editors.SubFieldsEditor(self._definition())
        assert set(editor._editors) == {"edges_ok", "lighting", "note"}

    def test_round_trip(self, editors: Any) -> None:
        editor = editors.SubFieldsEditor(self._definition())
        payload = {"edges_ok": True, "lighting": "Harsh", "note": "soft"}
        editor.set_value(payload)
        assert editor.value() == payload

    def test_undeclared_keys_are_preserved(self, editors: Any) -> None:
        """The preserve-everything rule has to hold inside nested objects too."""
        editor = editors.SubFieldsEditor(self._definition())
        editor.set_value({"edges_ok": False, "legacy_key": 7, "another": "x"})
        result = editor.value()
        assert result["legacy_key"] == 7
        assert result["another"] == "x"

    def test_child_paths_are_dotted(self, editors: Any) -> None:
        editor = editors.SubFieldsEditor(self._definition())
        assert editor._editors["note"].path == "inspection.note"

    def test_missing_child_falls_back_to_its_default(self, editors: Any) -> None:
        editor = editors.SubFieldsEditor(self._definition())
        editor.set_value({})
        assert editor.value()["edges_ok"] is False

    def test_editing_a_child_emits_the_whole_object(self, editors: Any) -> None:
        editor = editors.SubFieldsEditor(self._definition())
        editor.set_value({"edges_ok": False, "lighting": "Even", "note": ""})
        seen: list[Any] = []
        editor.valueEdited.connect(lambda p, v: seen.append((p, v)))
        editor._editors["note"].set_value("typed")
        editor._on_child_edited("inspection.note", "typed")
        assert seen and seen[-1][0] == "inspection"
        assert isinstance(seen[-1][1], dict)


class TestFieldRowAffordances:
    def test_row_exposes_separate_clear_and_edit_controls(self, editors: Any) -> None:
        """The X clears a value; the gear edits the field. Never conflated."""
        definition = FieldDefinition(name="f", type=FieldType.STRING)
        editor = editors.create_field_editor(definition)
        row = editors.FieldRow(definition, editor)
        assert row.clear_button is not row.menu_button
        assert "Clear the value" in row.clear_button.toolTip()
        assert "field" in row.menu_button.toolTip().lower()

    def test_field_editing_is_opt_in(self, editors: Any) -> None:
        definition = FieldDefinition(name="f", type=FieldType.STRING)
        row = editors.FieldRow(definition, editors.create_field_editor(definition))
        assert not row.menu_button.isVisible()
        row.set_field_editable(True)
        assert row.menu_button.isVisibleTo(row)
