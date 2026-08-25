"""JSON reading, atomic writing, model-output extraction and diffing.

Imported and model-generated JSON is untrusted input, so the emphasis here is
on hostile and malformed cases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.utils.json_utils import (
    FieldDiff,
    JsonError,
    deep_equal,
    deep_merge,
    diff_records,
    dumps,
    extract_json_object,
    flatten,
    read_json,
    read_json_safe,
    read_jsonl,
    to_jsonable,
    write_json_atomic,
    write_jsonl_atomic,
)


class TestReading:
    def test_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        write_json_atomic(path, {"a": [1, 2, {"b": True}]})
        assert read_json(path) == {"a": [1, 2, {"b": True}]}

    def test_missing_file_is_actionable(self, tmp_path: Path) -> None:
        with pytest.raises(JsonError) as info:
            read_json(tmp_path / "nope.json")
        assert "nope.json" in str(info.value)

    def test_malformed_json_points_at_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text('{\n  "a": 1,\n  "b":\n}', encoding="utf-8")
        with pytest.raises(JsonError) as info:
            read_json(path)
        message = str(info.value)
        assert "line" in message.lower()

    def test_trailing_comma_hint(self, tmp_path: Path) -> None:
        path = tmp_path / "comma.json"
        path.write_text('{"a": 1,}', encoding="utf-8")
        with pytest.raises(JsonError) as info:
            read_json(path)
        assert "comma" in str(info.value).lower()

    def test_safe_variant_never_raises(self, tmp_path: Path) -> None:
        data, error = read_json_safe(tmp_path / "missing.json")
        assert data is None and error

    def test_utf8_bom_is_handled(self, tmp_path: Path) -> None:
        path = tmp_path / "bom.json"
        path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"k": "v"}).encode("utf-8"))
        assert read_json(path) == {"k": "v"}

    def test_unicode_content(self, tmp_path: Path) -> None:
        path = tmp_path / "u.json"
        write_json_atomic(path, {"label": "café ☕ 日本語"})
        assert read_json(path)["label"] == "café ☕ 日本語"

    def test_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.json"
        path.write_text("", encoding="utf-8")
        with pytest.raises(JsonError):
            read_json(path)


class TestJsonLines:
    def test_reads_every_line(self, tmp_path: Path) -> None:
        path = tmp_path / "d.jsonl"
        write_jsonl_atomic(path, [{"i": 1}, {"i": 2}, {"i": 3}])
        rows = list(read_jsonl(path))
        assert [row[1]["i"] for row in rows] == [1, 2, 3]
        assert all(row[2] is None for row in rows)

    def test_bad_line_does_not_stop_parsing(self, tmp_path: Path) -> None:
        path = tmp_path / "d.jsonl"
        path.write_text('{"i": 1}\nnot json\n{"i": 3}\n', encoding="utf-8")
        rows = list(read_jsonl(path))
        assert len(rows) == 3
        assert rows[1][2] is not None, "the bad line must report an error"
        assert rows[2][1] == {"i": 3}, "parsing must continue past it"

    def test_blank_lines_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "d.jsonl"
        path.write_text('{"i": 1}\n\n\n{"i": 2}\n', encoding="utf-8")
        assert len(list(read_jsonl(path))) == 2


class TestAtomicWrite:
    def test_existing_file_survives_a_failed_write(self, tmp_path: Path) -> None:
        """A serialisation failure must not truncate the previous good file."""
        path = tmp_path / "keep.json"
        write_json_atomic(path, {"good": True})

        class Explosive:
            def __repr__(self) -> str:
                raise RuntimeError("boom")

        try:
            write_json_atomic(path, {"bad": Explosive()})
        except Exception:
            pass
        assert read_json(path) == {"good": True}

    def test_no_temp_files_left_behind(self, tmp_path: Path) -> None:
        write_json_atomic(tmp_path / "x.json", {"a": 1})
        assert [p.name for p in tmp_path.iterdir()] == ["x.json"]

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        path = tmp_path / "deep" / "nested" / "x.json"
        write_json_atomic(path, {"a": 1})
        assert path.exists()


class TestToJsonable:
    def test_handles_exotic_types(self) -> None:
        from datetime import datetime, timezone
        from enum import Enum

        class Colour(Enum):
            RED = "red"

        payload = {
            "when": datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            "path": Path("a/b"),
            "colour": Colour.RED,
            "set": {1},
            "tuple": (1, 2),
        }
        result = to_jsonable(payload)
        json.dumps(result)
        assert result["colour"] == "red"
        assert result["path"] == "a/b"
        assert result["tuple"] == [1, 2]

    def test_dumps_is_stable(self) -> None:
        assert dumps({"b": 1, "a": 2}, indent=None, sort_keys=True) == '{"a": 2, "b": 1}'


class TestExtractJsonObject:
    """Model output arrives wrapped in every imaginable way (spec 33)."""

    def test_plain_object(self) -> None:
        assert extract_json_object('{"a": 1}') == {"a": 1}

    def test_fenced_block(self) -> None:
        assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}

    def test_untagged_fence(self) -> None:
        assert extract_json_object('```\n{"a": 1}\n```') == {"a": 1}

    def test_prose_preamble(self) -> None:
        assert extract_json_object('Sure! Here you go:\n{"a": 1}') == {"a": 1}

    def test_trailing_commentary(self) -> None:
        assert extract_json_object('{"a": 1}\n\nHope that helps!') == {"a": 1}

    def test_bare_array(self) -> None:
        assert extract_json_object("[1, 2, 3]") == [1, 2, 3]

    def test_nested_braces_inside_strings(self) -> None:
        text = 'Result: {"note": "a } brace", "n": 1} done'
        assert extract_json_object(text) == {"note": "a } brace", "n": 1}

    def test_escaped_quotes(self) -> None:
        text = '{"note": "he said \\"hi\\"", "n": 1}'
        assert extract_json_object(text)["note"] == 'he said "hi"'

    def test_objects_with_nested_structures(self) -> None:
        text = 'blah {"objects": [{"bbox": [1,2,3,4], "meta": {"x": {"y": 1}}}]} blah'
        assert extract_json_object(text)["objects"][0]["meta"]["x"]["y"] == 1

    @pytest.mark.parametrize("text", ["", "   ", "no json at all", "I cannot help with that."])
    def test_unusable_responses_raise(self, text: str) -> None:
        with pytest.raises(JsonError):
            extract_json_object(text)

    def test_error_quotes_the_response(self) -> None:
        with pytest.raises(JsonError) as info:
            extract_json_object("I refuse to answer")
        assert "refuse" in str(info.value)


class TestDeepEqual:
    def test_numeric_equivalence(self) -> None:
        assert deep_equal(1, 1.0)
        assert deep_equal({"a": [1, 2]}, {"a": [1.0, 2.0]})

    def test_bool_is_not_one(self) -> None:
        assert not deep_equal(True, 1)

    def test_structure_differences(self) -> None:
        assert not deep_equal({"a": 1}, {"a": 1, "b": 2})
        assert not deep_equal([1, 2], [1, 2, 3])


class TestDiffRecords:
    def test_detects_changes_and_additions(self) -> None:
        current = {"label": "A", "confidence": "Medium"}
        suggested = {"label": "B", "confidence": "Medium", "notes": "new"}
        diffs = {d.path: d for d in diff_records(current, suggested)}
        assert diffs["label"].status == "changed"
        assert diffs["notes"].status == "added"
        assert "confidence" not in diffs

    def test_unmentioned_fields_are_not_treated_as_removals(self) -> None:
        """A model that omits a field must not be read as deleting it."""
        diffs = diff_records({"a": 1, "b": 2}, {"a": 9})
        paths = {d.path for d in diffs}
        assert paths == {"a"}

    def test_include_unchanged(self) -> None:
        diffs = diff_records({"a": 1}, {"a": 1}, include_unchanged=True)
        assert len(diffs) == 1 and diffs[0].status == "unchanged"

    def test_nested_objects_compare_wholesale(self) -> None:
        diffs = diff_records(
            {"checklist": {"q1": 0, "q2": 1}}, {"checklist": {"q1": 1, "q2": 1}}
        )
        assert len(diffs) == 1 and diffs[0].path == "checklist"

    def test_rendering_is_display_safe(self) -> None:
        diff = FieldDiff(path="x", current=None, suggested={"a": 1}, status="added")
        assert diff.render_current() == "—"
        assert "a" in diff.render_suggested()


class TestMergeAndFlatten:
    def test_deep_merge_does_not_mutate_the_base(self) -> None:
        base = {"a": {"x": 1}}
        merged = deep_merge(base, {"a": {"y": 2}})
        assert merged == {"a": {"x": 1, "y": 2}}
        assert base == {"a": {"x": 1}}

    def test_flatten(self) -> None:
        assert flatten({"a": {"b": {"c": 1}}, "d": 2}) == {"a.b.c": 1, "d": 2}

    def test_flatten_keeps_empty_dicts_as_leaves(self) -> None:
        assert flatten({"a": {}}) == {"a": {}}
