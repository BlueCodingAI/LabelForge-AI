"""Image/annotation pairing and manifest import (spec sections 7, 60, 61)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from app.constants import Severity
from app.models.dataset import Dataset, ImageRecord
from app.models.schema import default_schema
from app.services.import_service import (
    ImportOptions,
    ImportService,
    build_field_definitions,
    discover_unknown_fields,
)


@pytest.fixture
def service(qapp: Any) -> ImportService:
    return ImportService()


def _image(path: Path, size: tuple[int, int] = (640, 480)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (50, 70, 90)).save(path)
    return path


class TestFolderImport:
    def test_pairs_sidecar_json(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        result = service.import_folder(paired_dataset, ImportOptions())
        assert len(result.records) == 3
        assert result.annotated_count == 2
        assert result.unannotated_count == 1

    def test_missing_json_is_not_an_error(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        """The headline rule from spec 7: no JSON means UNANNOTATED, not a crash."""
        result = service.import_folder(paired_dataset, ImportOptions())
        unannotated = [r for r in result.records if not r.is_annotated]
        assert len(unannotated) == 1
        assert unannotated[0].file_name == "img003.jpg"
        assert unannotated[0].load_error is None
        assert not any(i.severity is Severity.ERROR for i in result.issues)

    def test_dimensions_are_probed(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        result = service.import_folder(paired_dataset, ImportOptions())
        assert all(r.width == 900 and r.height == 700 for r in result.records)

    def test_source_annotation_path_is_recorded(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        result = service.import_folder(paired_dataset, ImportOptions())
        annotated = [r for r in result.records if r.is_annotated]
        assert all(r.source_annotation_path is not None for r in annotated)

    def test_records_arrive_natural_sorted(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        for name in ("img10.png", "img2.png", "img1.png"):
            _image(tmp_path / name)
        result = service.import_folder(tmp_path, ImportOptions())
        assert [r.file_name for r in result.records] == ["img1.png", "img2.png", "img10.png"]

    def test_recursive_toggle(self, service: ImportService, tmp_path: Path) -> None:
        _image(tmp_path / "top.png")
        _image(tmp_path / "sub" / "nested.png")
        shallow = service.import_folder(tmp_path, ImportOptions(recursive=False))
        deep = service.import_folder(tmp_path, ImportOptions(recursive=True))
        assert len(shallow.records) == 1
        assert len(deep.records) == 2

    def test_annotations_subfolder_is_found(
        self, service: ImportService, tmp_path: Path, sample_records: list[dict[str, Any]]
    ) -> None:
        _image(tmp_path / "images" / "a.png")
        (tmp_path / "annotations").mkdir()
        (tmp_path / "annotations" / "a.json").write_text(
            json.dumps(sample_records), encoding="utf-8"
        )
        result = service.import_folder(tmp_path / "images", ImportOptions())
        assert result.records[0].annotation_count == 2

    def test_duplicate_skipping(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        first = service.import_folder(paired_dataset, ImportOptions())
        existing = Dataset(images=first.records)
        second = service.import_folder(
            paired_dataset, ImportOptions(skip_duplicates=True), existing
        )
        assert second.skipped_duplicates == 3
        assert not second.records

    def test_duplicates_can_be_allowed(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        first = service.import_folder(paired_dataset, ImportOptions())
        existing = Dataset(images=first.records)
        second = service.import_folder(
            paired_dataset, ImportOptions(skip_duplicates=False), existing
        )
        assert len(second.records) == 3

    def test_hashes_are_optional(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        without = service.import_folder(paired_dataset, ImportOptions(compute_hashes=False))
        assert all(r.sha256 is None for r in without.records)
        with_hashes = service.import_folder(paired_dataset, ImportOptions(compute_hashes=True))
        assert all(r.sha256 and len(r.sha256) == 64 for r in with_hashes.records)


class TestBrokenInput:
    def test_corrupt_image_is_reported_but_still_imported(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        (tmp_path / "corrupt.jpg").write_bytes(b"definitely not a jpeg")
        _image(tmp_path / "fine.png")
        result = service.import_folder(tmp_path, ImportOptions())
        assert len(result.records) == 2, "one bad file must not abort the batch"
        corrupt = next(r for r in result.records if r.file_name == "corrupt.jpg")
        assert corrupt.load_error
        assert any(i.severity is Severity.ERROR for i in result.issues)

    def test_malformed_sidecar_is_reported(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "a.png")
        (tmp_path / "a.json").write_text('{"bbox": [1,2,3, }', encoding="utf-8")
        result = service.import_folder(tmp_path, ImportOptions())
        assert len(result.records) == 1
        assert result.records[0].annotation_count == 0
        assert any(i.severity is Severity.ERROR for i in result.issues)

    def test_sidecar_with_wrong_shape(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "a.png")
        (tmp_path / "a.json").write_text('"just a string"', encoding="utf-8")
        result = service.import_folder(tmp_path, ImportOptions())
        assert result.records[0].annotation_count == 0
        assert any(i.severity is Severity.WARNING for i in result.issues)

    def test_malformed_bbox_survives_import(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "a.png")
        (tmp_path / "a.json").write_text(
            json.dumps([{"bbox": "broken", "label": "X"}]), encoding="utf-8"
        )
        result = service.import_folder(tmp_path, ImportOptions())
        annotation = result.records[0].annotations[0]
        assert annotation.bbox is None
        assert annotation.invalid_bbox_raw == "broken"


class TestManifestImport:
    def test_images_key_object(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "images" / "m1.png")
        _image(tmp_path / "images" / "m2.png")
        (tmp_path / "dataset.json").write_text(
            json.dumps(
                {
                    "images": [
                        {"file": "images/m1.png", "annotations": [{"bbox": [1, 2, 30, 40], "label": "A"}]},
                        {"file": "images/m2.png", "annotations": []},
                    ]
                }
            ),
            encoding="utf-8",
        )
        result = service.import_manifest(tmp_path / "dataset.json", ImportOptions())
        assert len(result.records) == 2
        assert result.records[0].annotation_count == 1

    def test_array_of_per_image_records(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "a.png")
        (tmp_path / "d.json").write_text(
            json.dumps([{"image": "a.png", "objects": [{"bbox": [0, 0, 5, 5], "label": "A"}]}]),
            encoding="utf-8",
        )
        result = service.import_manifest(tmp_path / "d.json", ImportOptions())
        assert len(result.records) == 1 and result.records[0].annotation_count == 1

    def test_filename_keyed_map(self, service: ImportService, tmp_path: Path) -> None:
        _image(tmp_path / "a.png")
        _image(tmp_path / "b.png")
        (tmp_path / "d.json").write_text(
            json.dumps({"a.png": [{"bbox": [0, 0, 5, 5], "label": "A"}], "b.png": []}),
            encoding="utf-8",
        )
        result = service.import_manifest(tmp_path / "d.json", ImportOptions())
        assert len(result.records) == 2

    def test_jsonl_manifest(self, service: ImportService, tmp_path: Path) -> None:
        _image(tmp_path / "a.png")
        _image(tmp_path / "b.png")
        lines = [
            json.dumps({"image": "a.png", "annotations": [{"bbox": [0, 0, 5, 5], "label": "A"}]}),
            json.dumps({"image": "b.png", "annotations": []}),
        ]
        (tmp_path / "d.jsonl").write_text("\n".join(lines), encoding="utf-8")
        result = service.import_manifest(tmp_path / "d.jsonl", ImportOptions())
        assert len(result.records) == 2

    def test_jsonl_bad_line_does_not_abort(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "a.png")
        (tmp_path / "d.jsonl").write_text(
            'not json\n' + json.dumps({"image": "a.png", "annotations": []}) + "\n",
            encoding="utf-8",
        )
        result = service.import_manifest(tmp_path / "d.jsonl", ImportOptions())
        assert len(result.records) == 1
        assert any(i.severity is Severity.WARNING for i in result.issues)

    def test_vlm_conversation_manifest(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        """Round-tripping our own conversation export back in."""
        _image(tmp_path / "images" / "c.png")
        payload = json.dumps({"objects": [{"bbox": [1, 2, 30, 40], "label": "ObjectTypeA"}]})
        (tmp_path / "d.jsonl").write_text(
            json.dumps(
                {
                    "image": "images/c.png",
                    "conversations": [
                        {"from": "human", "value": "<image>\nAnalyze"},
                        {"from": "gpt", "value": payload},
                    ],
                }
            ),
            encoding="utf-8",
        )
        result = service.import_manifest(tmp_path / "d.jsonl", ImportOptions())
        assert len(result.records) == 1
        assert result.records[0].annotation_count == 1
        assert result.records[0].annotations[0].get_field("label") == "ObjectTypeA"

    def test_missing_referenced_image_is_reported_not_fatal(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        _image(tmp_path / "present.png")
        (tmp_path / "d.json").write_text(
            json.dumps(
                {
                    "images": [
                        {"file": "present.png", "annotations": []},
                        {"file": "gone.png", "annotations": []},
                    ]
                }
            ),
            encoding="utf-8",
        )
        result = service.import_manifest(tmp_path / "d.json", ImportOptions())
        assert len(result.records) == 1
        assert any(i.severity is Severity.ERROR for i in result.issues)

    def test_bare_annotation_array_is_explained(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        """A bare array cannot name its image; say so rather than failing silently."""
        (tmp_path / "d.json").write_text(
            json.dumps([{"bbox": [0, 0, 5, 5], "label": "A"}]), encoding="utf-8"
        )
        result = service.import_manifest(tmp_path / "d.json", ImportOptions())
        assert not result.records
        assert any("sidecar" in i.message for i in result.issues)

    def test_base_dir_override(self, service: ImportService, tmp_path: Path) -> None:
        _image(tmp_path / "pics" / "a.png")
        manifest = tmp_path / "meta" / "d.json"
        manifest.parent.mkdir()
        manifest.write_text(
            json.dumps({"images": [{"file": "a.png", "annotations": []}]}), encoding="utf-8"
        )
        result = service.import_manifest(
            manifest, ImportOptions(), base_dir=tmp_path / "pics"
        )
        assert len(result.records) == 1


class TestMixedPaths:
    def test_import_paths_handles_folders_files_and_manifests(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        folder = tmp_path / "folder"
        _image(folder / "a.png")
        loose = _image(tmp_path / "loose.png")
        result = service.import_paths([folder, loose], ImportOptions())
        assert len(result.records) == 2

    def test_unsupported_file_is_noted(
        self, service: ImportService, tmp_path: Path
    ) -> None:
        (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
        result = service.import_paths([tmp_path / "notes.txt"], ImportOptions())
        assert not result.records
        assert any(i.severity is Severity.INFO for i in result.issues)


class TestUnknownFields:
    def test_discovery_finds_novel_keys(self, sample_records: list[dict[str, Any]]) -> None:
        unknown = discover_unknown_fields(sample_records, default_schema())
        assert "real_score" in unknown
        assert "decoy_score" in unknown
        assert "label" not in unknown, "label is already in the default schema"

    def test_bbox_is_never_reported_as_unknown(
        self, sample_records: list[dict[str, Any]]
    ) -> None:
        unknown = discover_unknown_fields(sample_records, default_schema())
        assert "bbox" not in unknown

    def test_samples_are_bounded(self) -> None:
        records = [{"x": i} for i in range(500)]
        unknown = discover_unknown_fields(records, default_schema())
        assert 0 < len(unknown["x"]) <= 20

    def test_definitions_carry_inferred_types(
        self, sample_records: list[dict[str, Any]]
    ) -> None:
        unknown = discover_unknown_fields(sample_records, default_schema())
        definitions = {d.name: d for d in build_field_definitions(unknown)}
        assert definitions["real_score"].type.value == "integer"
        assert definitions["decoy_score"].type.value == "integer"

    def test_nested_object_value_type_is_inferred(self) -> None:
        """An unknown ``object`` field learns what its leaves look like."""
        records = [
            {"custom_checks": {"a": 0, "b": 1}},
            {"custom_checks": {"a": 1, "b": 0}},
        ]
        unknown = discover_unknown_fields(records, default_schema())
        definition = build_field_definitions(unknown)[0]
        assert definition.name == "custom_checks"
        assert definition.type.value == "object"
        assert definition.value_type is not None
        assert definition.value_type.value == "integer"

    def test_schema_fields_are_not_reported_as_unknown(
        self, sample_records: list[dict[str, Any]]
    ) -> None:
        unknown = discover_unknown_fields(sample_records, default_schema())
        for known in ("label", "authenticity", "checklist_reasoning", "scores"):
            assert known not in unknown, f"{known} is already in the default schema"

    def test_import_surfaces_unknown_fields(
        self, service: ImportService, paired_dataset: Path
    ) -> None:
        result = service.import_folder(paired_dataset, ImportOptions())
        assert "real_score" in result.unknown_fields
        assert "checklist_reasoning" in result.unknown_fields
