"""Export formatting and export-time safety (spec sections 23, 62, 63, 67)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.constants import ExportFormat, ReviewState
from app.models.project import ExportConfig, Project
from app.services.export_service import ExportService


@pytest.fixture
def service(qapp: Any) -> ExportService:
    return ExportService()


@pytest.fixture
def project_with_images(populated_service: Any) -> Project:
    return populated_service.project


def _config(output: Path, fmt: ExportFormat, **kwargs: Any) -> ExportConfig:
    defaults: dict[str, Any] = {
        "output_folder": output,
        "format": fmt,
        "copy_images": True,
        "write_manifest": True,
        "block_on_errors": False,
    }
    defaults.update(kwargs)
    return ExportConfig(**defaults)


class TestIndividualJson:
    def test_layout(self, service: ExportService, project_with_images: Project, tmp_path: Path) -> None:
        out = tmp_path / "out"
        result = service.export(project_with_images, _config(out, ExportFormat.IMAGES_AND_JSON))
        assert result.ok, result.errors
        assert (out / "images").is_dir()
        assert (out / "annotations").is_dir()
        assert len(list((out / "images").iterdir())) == 3

    def test_annotation_file_is_a_bare_array(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        """Matches the documented import format, so exports round-trip."""
        out = tmp_path / "out"
        service.export(project_with_images, _config(out, ExportFormat.IMAGES_AND_JSON))
        data = json.loads((out / "annotations" / "img001.json").read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert data[0]["label"] == "ObjectTypeA"
        assert data[0]["bbox"] == [100, 250, 400, 600]

    def test_unknown_fields_are_exported(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(project_with_images, _config(out, ExportFormat.IMAGES_AND_JSON))
        data = json.loads((out / "annotations" / "img001.json").read_text(encoding="utf-8"))
        assert data[0]["real_score"] == 0
        assert data[0]["decoy_score"] == 2
        assert data[0]["checklist_reasoning"]["q4_feature_d"] == 1

    def test_provenance_is_opt_in(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "plain"
        service.export(
            project_with_images,
            _config(out, ExportFormat.IMAGES_AND_JSON, include_provenance=False),
        )
        data = json.loads((out / "annotations" / "img001.json").read_text(encoding="utf-8"))
        assert "_metadata" not in data[0]

        out2 = tmp_path / "with_meta"
        service.export(
            project_with_images,
            _config(out2, ExportFormat.IMAGES_AND_JSON, include_provenance=True),
        )
        data2 = json.loads((out2 / "annotations" / "img001.json").read_text(encoding="utf-8"))
        assert "_metadata" in data2[0]
        assert data2[0]["_metadata"]["created_by"]

    def test_integer_bbox_toggle(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        record = project_with_images.dataset.images[0]
        record.annotations[0].bbox = record.annotations[0].bbox.model_copy(
            update={"x1": 10.7}
        )
        out = tmp_path / "ints"
        service.export(
            project_with_images, _config(out, ExportFormat.IMAGES_AND_JSON, integer_bbox=True)
        )
        data = json.loads((out / "annotations" / "img001.json").read_text(encoding="utf-8"))
        assert all(isinstance(v, int) for v in data[0]["bbox"])

    def test_skip_unannotated(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(
            project_with_images,
            _config(out, ExportFormat.IMAGES_AND_JSON, skip_unannotated=True),
        )
        assert len(list((out / "images").iterdir())) == 2

    def test_only_reviewed(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        project_with_images.dataset.images[0].review_state = ReviewState.APPROVED
        out = tmp_path / "out"
        service.export(
            project_with_images,
            _config(out, ExportFormat.IMAGES_AND_JSON, only_reviewed=True),
        )
        assert len(list((out / "images").iterdir())) == 1


class TestManifestAndJsonl:
    def test_manifest_shape(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        result = service.export(project_with_images, _config(out, ExportFormat.MANIFEST))
        assert result.ok, result.errors
        data = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
        assert "images" in data and len(data["images"]) == 3
        first = data["images"][0]
        assert "annotations" in first
        assert first.get("width") == 900

    def test_jsonl_one_record_per_line(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        result = service.export(project_with_images, _config(out, ExportFormat.JSONL))
        assert result.ok, result.errors
        lines = (out / "dataset.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        for line in lines:
            json.loads(line)  # every line must parse independently


class TestVlmConversation:
    def test_shape(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        result = service.export(
            project_with_images, _config(out, ExportFormat.VLM_CONVERSATION)
        )
        assert result.ok, result.errors
        line = json.loads(
            (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        assert "image" in line and "conversations" in line
        turns = line["conversations"]
        assert turns[0]["from"] == "human"
        assert turns[-1]["from"] == "gpt"

    def test_assistant_payload_is_valid_json(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(project_with_images, _config(out, ExportFormat.VLM_CONVERSATION))
        line = json.loads(
            (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        payload = json.loads(line["conversations"][-1]["value"])
        assert "objects" in payload
        assert isinstance(payload["objects"], list)

    def test_instruction_template_substitution(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(
            project_with_images,
            _config(
                out,
                ExportFormat.VLM_CONVERSATION,
                conversation_instruction="File {{filename}} is {{image_width}}x{{image_height}}",
            ),
        )
        line = json.loads(
            (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        value = line["conversations"][0]["value"]
        assert "{{" not in value, "every placeholder must be substituted"
        assert "900x700" in value

    def test_custom_role_names(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(
            project_with_images,
            _config(
                out,
                ExportFormat.VLM_CONVERSATION,
                conversation_human_role="user",
                conversation_assistant_role="assistant",
            ),
        )
        line = json.loads(
            (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        assert line["conversations"][0]["from"] == "user"
        assert line["conversations"][-1]["from"] == "assistant"


class TestManifestFile:
    def test_reproducibility_manifest(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(
            project_with_images,
            _config(out, ExportFormat.JSONL, write_manifest=True),
        )
        manifest = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
        assert manifest["image_count"] == 3
        assert "exported_at" in manifest
        assert "export_config" in manifest

    def test_manifest_contains_no_secrets(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        from app.models.model_config import example_model_config

        config = example_model_config()
        config.api_key = "sk-super-secret-value"
        project_with_images.model_servers = [config]

        out = tmp_path / "out"
        service.export(project_with_images, _config(out, ExportFormat.JSONL))
        text = (out / "dataset_manifest.json").read_text(encoding="utf-8")
        assert "sk-super-secret-value" not in text

    def test_manifest_can_be_disabled(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        service.export(
            project_with_images, _config(out, ExportFormat.JSONL, write_manifest=False)
        )
        assert not (out / "dataset_manifest.json").exists()


class TestSafety:
    def test_source_images_are_never_modified(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        sources = {
            record.file_path: record.file_path.read_bytes()
            for record in project_with_images.dataset.images
        }
        service.export(
            project_with_images, _config(tmp_path / "out", ExportFormat.IMAGES_AND_JSON)
        )
        for path, content in sources.items():
            assert path.read_bytes() == content

    def test_source_json_is_never_overwritten(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        sidecars = {
            record.source_annotation_path: record.source_annotation_path.read_text(
                encoding="utf-8"
            )
            for record in project_with_images.dataset.images
            if record.source_annotation_path
        }
        service.export(
            project_with_images, _config(tmp_path / "out", ExportFormat.IMAGES_AND_JSON)
        )
        for path, content in sidecars.items():
            assert path.read_text(encoding="utf-8") == content

    def test_output_stays_inside_the_chosen_folder(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        """A crafted filename must not be able to escape the output folder."""
        record = project_with_images.dataset.images[0]
        record.file_path = record.file_path.with_name("..__..__evil.jpg")
        out = tmp_path / "out"
        service.export(project_with_images, _config(out, ExportFormat.IMAGES_AND_JSON))
        for written in out.rglob("*"):
            assert out.resolve() in written.resolve().parents or written.resolve() == out.resolve()

    def test_duplicate_basenames_do_not_clobber(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        """Two source folders with the same filename must both survive."""
        from PIL import Image

        other = tmp_path / "other"
        other.mkdir()
        duplicate = other / "img001.jpg"
        Image.new("RGB", (10, 10), (1, 2, 3)).save(duplicate)

        clone = project_with_images.dataset.images[0].model_copy(deep=True)
        clone.id = "cloned"
        clone.file_path = duplicate
        project_with_images.dataset.add(clone)

        out = tmp_path / "out"
        result = service.export(
            project_with_images, _config(out, ExportFormat.IMAGES_AND_JSON)
        )
        assert result.ok, result.errors
        assert len(list((out / "images").iterdir())) == 4, "no file may be silently overwritten"

    def test_preview_reports_counts_without_writing(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        preview = service.preview(project_with_images, _config(out, ExportFormat.JSONL))
        assert preview.image_count == 3
        assert preview.annotation_count == 4
        assert not out.exists(), "preview must not create anything"

    def test_block_on_errors(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        class FakeReport:
            error_count = 3
            warning_count = 0

        out = tmp_path / "out"
        result = service.export(
            project_with_images,
            _config(out, ExportFormat.JSONL, block_on_errors=True),
            validation_report=FakeReport(),
        )
        assert not result.ok
        assert result.errors
        assert not (out / "dataset.jsonl").exists()

    def test_reference_mode_does_not_copy(
        self, service: ExportService, project_with_images: Project, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        result = service.export(
            project_with_images,
            _config(out, ExportFormat.IMAGES_AND_JSON, copy_images=False),
        )
        assert result.ok
        assert result.copied_images == 0
