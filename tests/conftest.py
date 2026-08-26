"""Shared pytest fixtures.

Qt is imported lazily and the offscreen platform is forced before any Qt
module loads, so the suite runs headless in CI without a display.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

FIXTURE_ROOT = _ROOT / "tests" / "fixtures" / "sample_dataset"


# ---------------------------------------------------------------------------
# Plain data fixtures (no Qt)
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_record() -> dict[str, Any]:
    """The exact record shape from the project brief."""
    return {
        "bbox": [100, 250, 400, 600],
        "label": "ObjectTypeA",
        "authenticity": "Synthetic",
        "real_score": 0,
        "decoy_score": 2,
        "checklist_reasoning": {
            "q1_feature_a": 0,
            "q2_feature_b": 0,
            "q3_feature_c": 0,
            "q4_feature_d": 1,
            "q5_feature_e": 1,
            "q6_feature_f": 0,
        },
        "reasoning": "Explanation of why this object was classified this way.",
    }


@pytest.fixture
def sample_records(sample_record: dict[str, Any]) -> list[dict[str, Any]]:
    second = dict(sample_record)
    second["label"] = "ObjectTypeB"
    second["authenticity"] = "Genuine"
    second["bbox"] = [500, 100, 800, 420]
    second["real_score"] = 3
    return [sample_record, second]


@pytest.fixture
def fixture_dataset() -> Path:
    """Path to the generated on-disk sample dataset."""
    if not FIXTURE_ROOT.exists():
        pytest.skip("sample dataset fixture has not been generated")
    return FIXTURE_ROOT


@pytest.fixture
def tiny_image(tmp_path: Path) -> Path:
    """A real 64x48 PNG on disk."""
    from PIL import Image

    path = tmp_path / "tiny.png"
    Image.new("RGB", (64, 48), (30, 90, 140)).save(path)
    return path


@pytest.fixture
def paired_dataset(tmp_path: Path, sample_records: list[dict[str, Any]]) -> Path:
    """A folder of images with matching sidecar JSON, plus one without."""
    from PIL import Image

    folder = tmp_path / "paired"
    folder.mkdir()
    for index in range(1, 4):
        name = f"img{index:03d}"
        Image.new("RGB", (900, 700), (40, 60, 80)).save(folder / f"{name}.jpg")
        if index < 3:  # img003 deliberately has no annotations
            (folder / f"{name}.json").write_text(
                json.dumps(sample_records), encoding="utf-8"
            )
    return folder


# ---------------------------------------------------------------------------
# Qt fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def qapp() -> Iterator[Any]:
    """One QApplication for the whole session (Qt allows only one)."""
    from PyQt6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture(scope="session", autouse=True)
def isolated_settings(tmp_path_factory: Any) -> Iterator[Any]:
    """Point every test at a throwaway settings file.

    Without this the suite writes into the developer's real QSettings: saving
    a project pushes its path onto the recent list and stores API keys, so
    running the tests would leave temp paths in the application's Open Recent
    menu and pollute a real installation.
    """
    from PyQt6.QtCore import QSettings

    from app.settings import Settings

    path = tmp_path_factory.mktemp("settings") / "labelforge-test.ini"
    backend = QSettings(str(path), QSettings.Format.IniFormat)
    previous = Settings._instance
    Settings.set_instance(Settings(backend))
    try:
        yield Settings.instance()
    finally:
        Settings.set_instance(previous)


@pytest.fixture
def theme(qapp: Any) -> Any:
    from app.ui.theme import ThemeManager

    return ThemeManager()


@pytest.fixture
def project() -> Any:
    """A fresh project with the default schema and no images."""
    from app.models.project import Project
    from app.models.schema import default_schema

    return Project(schema_def=default_schema())


@pytest.fixture
def dataset_service(qapp: Any, project: Any) -> Any:
    """A DatasetService seeded with an empty project."""
    from app.services.dataset_service import DatasetService

    service = DatasetService()
    service.set_project(project)
    return service


@pytest.fixture
def populated_service(dataset_service: Any, paired_dataset: Path) -> Any:
    """A DatasetService holding three real images, two of them annotated."""
    from app.models.dataset import ImageRecord
    from app.utils.image_utils import probe_image
    from app.utils.json_utils import read_json

    records = []
    for image_path in sorted(paired_dataset.glob("*.jpg")):
        info = probe_image(image_path)
        record = ImageRecord(
            file_path=image_path, width=info.width, height=info.height
        )
        sidecar = image_path.with_suffix(".json")
        if sidecar.exists():
            record.load_annotation_records(read_json(sidecar))
            record.source_annotation_path = sidecar
        record.dirty = False
        records.append(record)
    dataset_service.add_images(records)
    # Go through the service, not the project, so its dirty-tracking
    # baseline stays in sync with the model.
    dataset_service.mark_saved()
    return dataset_service
