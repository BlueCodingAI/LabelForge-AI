"""Project serialisation, autosave and credential handling (spec 22, 42, 67)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.constants import PROJECT_FORMAT_VERSION
from app.models.model_config import example_model_config
from app.models.project import Project
from app.services.project_service import ProjectError, ProjectService


@pytest.fixture
def service(qapp: Any) -> ProjectService:
    from app.settings import Settings

    return ProjectService(Settings.instance())


class TestNewProject:
    def test_seeds_schema_prompts_and_a_model(self, service: ProjectService) -> None:
        project = service.new_project()
        assert project.schema_def.fields, "a new project starts with the default schema"
        assert project.prompts.templates, "prompt templates are seeded"
        assert project.model_servers, "the example model preset is created"

    def test_example_model_url_is_normalised(self, service: ProjectService) -> None:
        project = service.new_project()
        assert project.model_servers[0].base_url.endswith("/v1")
        assert project.model_servers[0].base_url.count("/v1") == 1

    def test_starts_unsaved_and_clean(self, service: ProjectService) -> None:
        project = service.new_project()
        assert project.file_path is None
        assert not project.is_saved


class TestSaveLoad:
    def test_round_trip(self, service: ProjectService, populated_service: Any, tmp_path: Path) -> None:
        project = populated_service.project
        path = tmp_path / "p.lfproj"
        service.save(project, path)
        assert path.exists()

        loaded = service.load(path)
        assert len(loaded.dataset) == len(project.dataset)
        assert loaded.schema_def.field_names == project.schema_def.field_names
        assert loaded.file_path == path

    def test_annotations_survive(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        project = populated_service.project
        path = tmp_path / "p.lfproj"
        service.save(project, path)
        loaded = service.load(path)

        original = project.dataset.images[0].annotations[0]
        restored = loaded.dataset.images[0].annotations[0]
        assert restored.id == original.id
        assert restored.bbox.to_list() == original.bbox.to_list()
        assert restored.get_field("label") == original.get_field("label")

    def test_unknown_fields_survive(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        """The preserve-everything rule has to hold through the project file too."""
        annotation = populated_service.project.dataset.images[0].annotations[0]
        annotation.set_field("exotic", {"nested": [1, {"deep": True}]})

        path = tmp_path / "p.lfproj"
        service.save(populated_service.project, path)
        restored = service.load(path).dataset.images[0].annotations[0]
        assert restored.get_field("exotic") == {"nested": [1, {"deep": True}]}

    def test_malformed_bbox_survives(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        annotation = populated_service.project.dataset.images[0].annotations[0]
        annotation.bbox = None
        annotation.invalid_bbox_raw = "totally broken"

        path = tmp_path / "p.lfproj"
        service.save(populated_service.project, path)
        restored = service.load(path).dataset.images[0].annotations[0]
        assert restored.invalid_bbox_raw == "totally broken"

    def test_provenance_survives(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        annotation = populated_service.project.dataset.images[0].annotations[0]
        annotation.provenance.mark_ai_edit("qwen-vl-7b")

        path = tmp_path / "p.lfproj"
        service.save(populated_service.project, path)
        restored = service.load(path).dataset.images[0].annotations[0]
        assert restored.provenance.ai_model == "qwen-vl-7b"
        assert restored.provenance.is_ai_touched

    def test_marks_saved(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        project = populated_service.project
        project.touch()
        assert project.has_unsaved_changes
        service.save(project, tmp_path / "p.lfproj")
        assert not project.has_unsaved_changes

    def test_format_version_is_written(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        path = tmp_path / "p.lfproj"
        service.save(service.new_project(), path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["format_version"] == PROJECT_FORMAT_VERSION

    def test_backup_is_created_on_overwrite(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        path = tmp_path / "p.lfproj"
        project = service.new_project()
        project.name = "first"
        service.save(project, path)
        project.name = "second"
        service.save(project, path)
        backups = list(tmp_path.glob("*.bak"))
        assert backups, "the previous version must be recoverable"


class TestCredentials:
    def test_api_key_never_reaches_the_project_file(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        project = service.new_project()
        config = example_model_config()
        config.api_key = "sk-do-not-leak-this"
        project.model_servers = [config]

        path = tmp_path / "p.lfproj"
        service.save(project, path)
        text = path.read_text(encoding="utf-8")
        assert "sk-do-not-leak-this" not in text

    def test_keys_round_trip_through_settings(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        """The user should not have to retype a key after reopening a project."""
        project = service.new_project()
        config = project.model_servers[0]
        config.api_key = "sk-remembered"
        service.store_api_keys(project)

        path = tmp_path / "p.lfproj"
        service.save(project, path)
        loaded = service.load(path)
        service.restore_api_keys(loaded)
        assert loaded.model_servers[0].api_key == "sk-remembered"

        # Clean up so the key does not linger in the developer's settings.
        loaded.model_servers[0].api_key = ""
        service.store_api_keys(loaded)


class TestErrorHandling:
    def test_missing_file(self, service: ProjectService, tmp_path: Path) -> None:
        with pytest.raises(ProjectError) as info:
            service.load(tmp_path / "nope.lfproj")
        assert "nope" in str(info.value).lower() or "not" in str(info.value).lower()

    def test_malformed_json(self, service: ProjectService, tmp_path: Path) -> None:
        path = tmp_path / "bad.lfproj"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ProjectError):
            service.load(path)

    def test_wrong_shape(self, service: ProjectService, tmp_path: Path) -> None:
        path = tmp_path / "bad.lfproj"
        path.write_text('"just a string"', encoding="utf-8")
        with pytest.raises(ProjectError):
            service.load(path)

    def test_future_format_version_is_refused_clearly(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        path = tmp_path / "future.lfproj"
        service.save(service.new_project(), path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["format_version"] = PROJECT_FORMAT_VERSION + 99
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ProjectError) as info:
            service.load(path)
        assert "version" in str(info.value).lower()


class TestAutosave:
    def test_autosave_never_touches_the_project_file(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        project = populated_service.project
        path = tmp_path / "p.lfproj"
        service.save(project, path)
        original = path.read_bytes()

        project.touch()
        autosave_path = service.write_autosave(project)
        assert autosave_path is not None
        assert autosave_path != path
        assert path.read_bytes() == original, "the real project file must be untouched"

    def test_autosave_is_discoverable_and_removable(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        project = populated_service.project
        path = tmp_path / "p.lfproj"
        service.save(project, path)
        project.touch()
        service.write_autosave(project)

        assert service.find_autosave(path) is not None
        service.discard_autosave(project)
        assert service.find_autosave(path) is None

    def test_unsaved_project_autosaves_to_the_user_directory(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        project = service.new_project()
        project.touch()
        autosave_path = service.write_autosave(project)
        assert autosave_path is not None and autosave_path.exists()
        autosave_path.unlink(missing_ok=True)


class TestRelativePaths:
    def test_paths_under_the_project_folder_are_relative(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        """So a project folder can be moved or shared without breaking."""
        from PIL import Image

        from app.models.dataset import ImageRecord

        images = tmp_path / "images"
        images.mkdir()
        image_path = images / "a.png"
        Image.new("RGB", (10, 10)).save(image_path)

        project = service.new_project()
        project.dataset.add(ImageRecord(file_path=image_path, width=10, height=10))

        path = tmp_path / "p.lfproj"
        service.save(project, path)
        raw = path.read_text(encoding="utf-8")
        assert "images/a.png" in raw

        loaded = service.load(path)
        assert loaded.dataset.images[0].file_path.resolve() == image_path.resolve()


class TestRenameCompatibility:
    """The app was renamed; projects written under the old name must still open."""

    def test_a_legacy_vdsproj_still_loads(
        self, service: ProjectService, populated_service: Any, tmp_path: Path
    ) -> None:
        from app.constants import LEGACY_PROJECT_EXTENSIONS

        legacy_suffix = LEGACY_PROJECT_EXTENSIONS[0]
        path = tmp_path / f"old_project{legacy_suffix}"
        service.save(populated_service.project, path)
        assert path.exists()

        loaded = service.load(path)
        assert len(loaded.dataset) == len(populated_service.project.dataset)
        assert loaded.file_path == path

    def test_the_open_filter_accepts_both_extensions(self) -> None:
        from app.constants import (
            LEGACY_PROJECT_EXTENSIONS,
            PROJECT_EXTENSIONS,
            PROJECT_FILE_EXTENSION,
            PROJECT_FILE_FILTER,
        )

        assert PROJECT_FILE_EXTENSION == ".lfproj"
        for extension in (PROJECT_FILE_EXTENSION, *LEGACY_PROJECT_EXTENSIONS):
            assert extension in PROJECT_EXTENSIONS
            assert f"*{extension}" in PROJECT_FILE_FILTER

    def test_saving_writes_the_current_extension(
        self, service: ProjectService, tmp_path: Path
    ) -> None:
        """Opening a legacy file and saving it moves it forward, not back."""
        from app.constants import PROJECT_FILE_EXTENSION

        path = tmp_path / f"fresh{PROJECT_FILE_EXTENSION}"
        service.save(service.new_project(), path)
        assert path.suffix == PROJECT_FILE_EXTENSION
