"""Exporting with augmentation.

Verifies the written files, not the intent: every exported image is reopened,
the marker's real pixel bounds are measured, and the bbox in the exported JSON
is checked against them. This is the end-to-end guard against an augmented
image shipping with the original image's boxes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.constants import ExportFormat
from app.models.annotation import Annotation, BBox
from app.models.augmentation import AugmentationKind
from app.models.dataset import ImageRecord
from app.models.project import ExportConfig

BOXES = ((60, 40, 180, 150), (220, 90, 330, 200), (30, 160, 140, 260))


@pytest.fixture
def augmented_project(qapp: Any, tmp_path: Path) -> Any:
    """Three marker images with a geometric-heavy pipeline armed."""
    from PIL import Image, ImageDraw

    from app.services.dataset_service import DatasetService
    from app.services.project_service import ProjectService
    from app.settings import Settings

    source = tmp_path / "src"
    source.mkdir()

    service = DatasetService()
    project = ProjectService(Settings.instance()).new_project()
    service.set_project(project)

    for index, box in enumerate(BOXES, start=1):
        image = Image.new("RGB", (400, 300), (12, 24, 36))
        draw = ImageDraw.Draw(image)
        draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=(255, 0, 0))
        path = source / f"img{index:03d}.png"
        image.save(path)

        record = ImageRecord(file_path=path, width=400, height=300)
        record.annotations = [
            Annotation(bbox=BBox.from_sequence(list(box)), fields={"label": "Marker"})
        ]
        record.dirty = False
        service.add_images([record])

    pipeline = project.augmentation
    pipeline.enabled = True
    pipeline.variants_per_image = 3
    pipeline.keep_original = True
    pipeline.seed = 42
    pipeline.min_visibility = 0.4
    for op in pipeline.ops:
        op.enabled = op.kind in (
            AugmentationKind.HORIZONTAL_FLIP,
            AugmentationKind.ROTATE_90,
            AugmentationKind.SCALE,
            AugmentationKind.CROP,
            AugmentationKind.BRIGHTNESS,
        )
        op.probability = 0.8

    return service, project, source


def _config(output: Path, **overrides: Any) -> ExportConfig:
    values: dict[str, Any] = {
        "output_folder": output,
        "format": ExportFormat.IMAGES_AND_JSON,
        "copy_images": True,
        "augment_on_export": True,
        "integer_bbox": False,
        "block_on_errors": False,
        "write_manifest": True,
    }
    values.update(overrides)
    return ExportConfig(**values)


def _measured(image: Any) -> list[float] | None:
    import numpy as np

    array = np.asarray(image.convert("RGB")).astype(np.int16)
    mask = (array[:, :, 0] > 110) & (array[:, :, 1] < 90) & (array[:, :, 2] < 90)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


class TestAugmentedExport:
    def test_writes_originals_and_variants(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        output = tmp_path / "export"
        result = ExportService().export(project, _config(output))

        assert result.ok, result.errors
        names = sorted(p.name for p in (output / "images").iterdir())
        assert len(names) == 12, names  # 3 originals + 3x3 variants
        assert "img001.png" in names
        assert any("_aug1" in name for name in names)

    def test_every_exported_box_matches_its_own_pixels(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        """The guard against augmented images keeping the original's boxes."""
        from PIL import Image

        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        output = tmp_path / "export"
        assert ExportService().export(project, _config(output)).ok

        checked = 0
        for image_path in sorted((output / "images").iterdir()):
            records = json.loads(
                (output / "annotations" / f"{image_path.stem}.json").read_text(
                    encoding="utf-8"
                )
            )
            if not records:
                continue  # the marker was cropped below the visibility floor
            with Image.open(image_path) as image:
                actual = _measured(image)
            assert actual is not None, f"{image_path.name}: box but no marker pixels"

            claimed = records[0]["bbox"]
            worst = max(abs(a - b) for a, b in zip(claimed, actual))
            assert worst <= 4.0, (
                f"{image_path.name}: JSON says {claimed}, pixels are at {actual}"
            )
            checked += 1

        assert checked >= 9, f"only verified {checked} files"

    def test_each_variant_gets_its_own_annotation_file(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        output = tmp_path / "export"
        ExportService().export(project, _config(output))

        for image_path in (output / "images").iterdir():
            sidecar = output / "annotations" / f"{image_path.stem}.json"
            assert sidecar.exists(), f"no annotations for {image_path.name}"

    def test_source_images_are_untouched(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        from PIL import Image

        from app.services.export_service import ExportService

        _service, project, source = augmented_project
        before = {p.name: p.read_bytes() for p in source.iterdir()}

        ExportService().export(project, _config(tmp_path / "export"))

        for name, content in before.items():
            assert (source / name).read_bytes() == content
            with Image.open(source / name) as image:
                assert image.size == (400, 300)

    def test_reproducible_with_a_seed(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        first = tmp_path / "a"
        second = tmp_path / "b"
        ExportService().export(project, _config(first))
        ExportService().export(project, _config(second))

        for image_path in (first / "images").iterdir():
            twin = second / "images" / image_path.name
            assert twin.exists()
            assert image_path.read_bytes() == twin.read_bytes(), (
                f"{image_path.name} differs between two seeded runs"
            )


class TestAugmentationIsOptIn:
    def test_off_by_default_exports_only_the_originals(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        output = tmp_path / "plain"
        ExportService().export(project, _config(output, augment_on_export=False))
        assert len(list((output / "images").iterdir())) == 3

    def test_a_disabled_pipeline_is_ignored(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        project.augmentation.enabled = False
        output = tmp_path / "plain"
        ExportService().export(project, _config(output))
        assert len(list((output / "images").iterdir())) == 3

    def test_annotations_only_mode_never_augments(
        self, augmented_project: Any, tmp_path: Path
    ) -> None:
        """There are no image files to augment when nothing is copied."""
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        output = tmp_path / "refs"
        result = ExportService().export(project, _config(output, copy_images=False))
        assert result.ok, result.errors
        assert not (output / "images").exists() or not list(
            (output / "images").iterdir()
        )
        # One annotation file per source image, not per variant.
        assert len(list((output / "annotations").iterdir())) == 3


class TestOtherFormats:
    @pytest.mark.parametrize(
        "export_format",
        [ExportFormat.JSONL, ExportFormat.MANIFEST, ExportFormat.VLM_CONVERSATION],
    )
    def test_variants_appear_in_every_format(
        self, augmented_project: Any, tmp_path: Path, export_format: ExportFormat
    ) -> None:
        from app.services.export_service import ExportService

        _service, project, _source = augmented_project
        output = tmp_path / export_format.value
        result = ExportService().export(
            project, _config(output, format=export_format)
        )
        assert result.ok, result.errors
        assert len(list((output / "images").iterdir())) == 12
