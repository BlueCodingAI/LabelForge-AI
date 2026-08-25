"""Validation checks (spec section 24)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.constants import FieldType, Severity
from app.models.annotation import Annotation, BBox
from app.models.dataset import ImageRecord
from app.models.project import Project
from app.models.schema import DatasetSchema, FieldDefinition, default_schema
from app.services.validation_service import ValidationService


@pytest.fixture
def service(qapp: Any) -> ValidationService:
    return ValidationService()


def _record(tmp_path: Path, **kwargs: Any) -> ImageRecord:
    defaults: dict[str, Any] = {
        "file_path": tmp_path / "img.jpg",
        "width": 1000,
        "height": 800,
    }
    defaults.update(kwargs)
    return ImageRecord(**defaults)


def _codes(issues: list[Any]) -> set[str]:
    return {issue.code for issue in issues}


class TestBBoxChecks:
    def test_valid_box_is_clean(self, service: ValidationService, tmp_path: Path) -> None:
        record = _record(
            tmp_path,
            annotations=[Annotation(bbox=BBox(x1=10, y1=10, x2=100, y2=100))],
        )
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        assert "bbox.outside_image" not in _codes(issues)
        assert "bbox.degenerate" not in _codes(issues)

    def test_out_of_bounds_is_an_error(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        record = _record(
            tmp_path,
            annotations=[Annotation(bbox=BBox(x1=10, y1=10, x2=5000, y2=100))],
        )
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        assert "bbox.outside_image" in _codes(issues)
        offender = next(i for i in issues if i.code == "bbox.outside_image")
        assert offender.severity is Severity.ERROR
        assert "px outside" in offender.message

    def test_degenerate_box(self, service: ValidationService, tmp_path: Path) -> None:
        record = _record(
            tmp_path,
            annotations=[Annotation(bbox=BBox(x1=10, y1=10, x2=10.2, y2=100))],
        )
        assert "bbox.degenerate" in _codes(
            service.validate_image(record, DatasetSchema(), check_files=False)
        )

    def test_malformed_bbox_is_reported_with_its_value(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        annotation = Annotation.from_record({"bbox": "nonsense", "label": "A"})
        record = _record(tmp_path, annotations=[annotation])
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        offender = next(i for i in issues if i.code == "bbox.malformed")
        assert offender.severity is Severity.ERROR
        assert "nonsense" in offender.message

    def test_missing_bbox_is_a_warning(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        record = _record(tmp_path, annotations=[Annotation(fields={"label": "A"})])
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        assert "bbox.missing" in _codes(issues)

    def test_duplicate_boxes_with_same_label(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        box = BBox(x1=10, y1=10, x2=110, y2=110)
        record = _record(
            tmp_path,
            annotations=[
                Annotation(bbox=box, fields={"label": "A"}),
                Annotation(bbox=box.model_copy(deep=True), fields={"label": "A"}),
            ],
        )
        schema = DatasetSchema(fields=[FieldDefinition(name="label")], label_field="label")
        assert "bbox.duplicate" in _codes(
            service.validate_image(record, schema, check_files=False)
        )

    def test_overlapping_boxes_with_different_labels_are_fine(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        box = BBox(x1=10, y1=10, x2=110, y2=110)
        record = _record(
            tmp_path,
            annotations=[
                Annotation(bbox=box, fields={"label": "A"}),
                Annotation(bbox=box.model_copy(deep=True), fields={"label": "B"}),
            ],
        )
        schema = DatasetSchema(fields=[FieldDefinition(name="label")], label_field="label")
        assert "bbox.duplicate" not in _codes(
            service.validate_image(record, schema, check_files=False)
        )

    def test_tiny_box_is_info(self, service: ValidationService, tmp_path: Path) -> None:
        record = _record(
            tmp_path,
            annotations=[Annotation(bbox=BBox(x1=0, y1=0, x2=3, y2=3))],
        )
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        tiny = [i for i in issues if i.code == "bbox.tiny"]
        assert tiny and tiny[0].severity is Severity.INFO

    def test_bounds_are_skipped_when_size_unknown(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        record = _record(
            tmp_path,
            width=0,
            height=0,
            annotations=[Annotation(bbox=BBox(x1=0, y1=0, x2=99999, y2=99999))],
        )
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        assert "bbox.outside_image" not in _codes(issues)
        assert "file.dimensions_unknown" in _codes(issues)


class TestFieldChecks:
    def test_required_missing(self, service: ValidationService, tmp_path: Path) -> None:
        schema = DatasetSchema(
            fields=[FieldDefinition(name="label", type=FieldType.STRING, required=True)]
        )
        record = _record(
            tmp_path,
            annotations=[Annotation(bbox=BBox(x1=0, y1=0, x2=9, y2=9), fields={"label": ""})],
        )
        issues = service.validate_image(record, schema, check_files=False)
        offender = next(i for i in issues if i.code == "field.required_missing")
        assert offender.severity is Severity.ERROR
        assert offender.field == "label"

    def test_invalid_enum(self, service: ValidationService, tmp_path: Path) -> None:
        schema = DatasetSchema(
            fields=[
                FieldDefinition(name="confidence", type=FieldType.ENUM, options=["High", "Low"])
            ]
        )
        record = _record(
            tmp_path,
            annotations=[
                Annotation(bbox=BBox(x1=0, y1=0, x2=9, y2=9), fields={"confidence": "Nope"})
            ],
        )
        issues = service.validate_image(record, schema, check_files=False)
        offender = next(i for i in issues if i.code == "field.invalid_enum")
        assert offender.severity is Severity.ERROR

    def test_out_of_range(self, service: ValidationService, tmp_path: Path) -> None:
        schema = DatasetSchema(
            fields=[FieldDefinition(name="score", type=FieldType.FLOAT, minimum=0, maximum=1)]
        )
        record = _record(
            tmp_path,
            annotations=[Annotation(bbox=BBox(x1=0, y1=0, x2=9, y2=9), fields={"score": 5.0})],
        )
        assert "field.out_of_range" in _codes(
            service.validate_image(record, schema, check_files=False)
        )

    def test_unknown_field_is_only_info(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        """Extra data is legal and preserved; it must not read as a problem."""
        record = _record(
            tmp_path,
            annotations=[
                Annotation(bbox=BBox(x1=0, y1=0, x2=9, y2=9), fields={"mystery": 1})
            ],
        )
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        unknown = [i for i in issues if i.code == "field.unknown"]
        assert unknown and unknown[0].severity is Severity.INFO
        assert "preserved" in unknown[0].message

    def test_nested_type_mismatch(self, service: ValidationService, tmp_path: Path) -> None:
        schema = DatasetSchema(
            fields=[FieldDefinition(name="scores", type=FieldType.OBJECT)]
        )
        record = _record(
            tmp_path,
            annotations=[
                Annotation(bbox=BBox(x1=0, y1=0, x2=9, y2=9), fields={"scores": [1, 2]})
            ],
        )
        codes = _codes(service.validate_image(record, schema, check_files=False))
        assert "field.nested_malformed" in codes or "field.type_mismatch" in codes


class TestFileChecks:
    def test_missing_file(self, service: ValidationService, tmp_path: Path) -> None:
        record = _record(tmp_path, file_path=tmp_path / "gone.jpg")
        issues = service.validate_image(record, DatasetSchema(), check_files=True)
        assert "file.missing" in _codes(issues)

    def test_file_check_can_be_skipped(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        record = _record(tmp_path, file_path=tmp_path / "gone.jpg")
        issues = service.validate_image(record, DatasetSchema(), check_files=False)
        assert "file.missing" not in _codes(issues)

    def test_load_error_is_reported(
        self, service: ValidationService, tmp_path: Path
    ) -> None:
        record = _record(tmp_path, load_error="image could not be decoded")
        assert "file.unreadable" in _codes(
            service.validate_image(record, DatasetSchema(), check_files=True)
        )

    def test_unannotated_image_is_info(
        self, service: ValidationService, tmp_path: Path, tiny_image: Path
    ) -> None:
        record = _record(tmp_path, file_path=tiny_image, width=64, height=48)
        issues = service.validate_image(record, DatasetSchema(), check_files=True)
        assert "annotation.none" in _codes(issues)
        assert all(i.severity is not Severity.ERROR for i in issues)


class TestProjectValidation:
    def test_counts_are_written_back(
        self, service: ValidationService, populated_service: Any
    ) -> None:
        project = populated_service.project
        project.dataset.images[0].annotations[0].bbox = BBox(x1=0, y1=0, x2=99999, y2=99999)
        report = service.validate_project(project, check_files=False)
        assert report.checked_images == 3
        assert all(r.validated for r in project.dataset.images)
        assert project.dataset.images[0].error_count > 0

    def test_duplicate_filenames(self, service: ValidationService, tmp_path: Path) -> None:
        project = Project(schema_def=default_schema())
        for folder in ("a", "b"):
            (tmp_path / folder).mkdir()
            project.dataset.add(
                ImageRecord(file_path=tmp_path / folder / "same.jpg", width=10, height=10)
            )
        report = service.validate_project(project, check_files=False)
        assert "file.duplicate_name" in {i.code for i in report.issues}

    def test_empty_project(self, service: ValidationService) -> None:
        report = service.validate_project(Project(), check_files=False)
        assert "project.empty" in {i.code for i in report.issues}

    def test_report_helpers(
        self, service: ValidationService, populated_service: Any
    ) -> None:
        report = service.validate_project(populated_service.project, check_files=False)
        assert report.error_count + report.warning_count + report.info_count == len(report.issues)
        assert report.summary()
        grouped = report.by_image()
        assert isinstance(grouped, dict)
        for issue in report.issues:
            assert issue.location()

    def test_ok_reflects_errors_only(
        self, service: ValidationService, populated_service: Any
    ) -> None:
        report = service.validate_project(populated_service.project, check_files=False)
        assert report.ok == (report.error_count == 0)

    def test_export_rows(
        self, service: ValidationService, populated_service: Any
    ) -> None:
        report = service.validate_project(populated_service.project, check_files=False)
        rows = report.to_rows()
        assert len(rows) == len(report.issues)
        if rows:
            assert set(rows[0]) >= {"severity", "code", "message", "image"}

    def test_cancellation_is_honoured(
        self, service: ValidationService, populated_service: Any
    ) -> None:
        report = service.validate_project(
            populated_service.project, check_files=False, cancel_check=lambda: True
        )
        assert report.cancelled
        assert report.checked_images == 0

    def test_path_conflict_warning(
        self, service: ValidationService, populated_service: Any, tmp_path: Path
    ) -> None:
        project = populated_service.project
        source = tmp_path / "source"
        source.mkdir()
        project.add_source_folder(source)
        project.export_config.output_folder = source / "exported"
        report = service.validate_project(project, check_files=False)
        assert "project.path_conflict" in {i.code for i in report.issues}
