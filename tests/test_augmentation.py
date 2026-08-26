"""Image augmentation, and the one thing that must never break about it.

Augmenting pixels is easy. The property these tests exist to defend is that a
geometric transform moves the **bounding boxes** with the pixels. A pipeline
that flips an image but leaves its boxes describing the original silently
poisons the dataset it was meant to enlarge, and nothing downstream would
notice.

Most of the geometry here is therefore checked *empirically*: a marker
rectangle is rendered, the transform is applied, the marker's real pixel bounds
are measured in the output, and the exported box is compared against them. That
checks the maths against reality rather than against itself.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from app.models.annotation import Annotation, BBox
from app.models.augmentation import (
    OP_SPECS,
    AugmentationKind,
    AugmentationOp,
    AugmentationPipeline,
    default_pipeline,
)

MARKER_BOX = (120.0, 80.0, 260.0, 210.0)
SIZE = (400, 300)


def _scene() -> tuple[Any, list[Annotation]]:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", SIZE, (10, 20, 30))
    draw = ImageDraw.Draw(image)
    # PIL's rectangle paints the end pixel, so the painted region is inclusive.
    draw.rectangle(
        [MARKER_BOX[0], MARKER_BOX[1], MARKER_BOX[2] - 1, MARKER_BOX[3] - 1],
        fill=(255, 0, 0),
    )
    annotation = Annotation(
        bbox=BBox.from_sequence(list(MARKER_BOX)), fields={"label": "Marker"}
    )
    return image, [annotation]


def _measured_bounds(image: Any) -> list[float] | None:
    """Axis-aligned bounds of the marker colour in the result."""
    import numpy as np

    array = np.asarray(image.convert("RGB")).astype(np.int16)
    mask = (array[:, :, 0] > 110) & (array[:, :, 1] < 90) & (array[:, :, 2] < 90)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _run(kind: AugmentationKind, params: dict[str, float] | None = None, seed: int = 1234):
    from app.services.augmentation_service import apply_pipeline

    pipeline = AugmentationPipeline(
        enabled=True,
        min_visibility=0.0,
        ops=[AugmentationOp.create(kind, probability=1.0, params=params or {})],
    )
    image, annotations = _scene()
    return apply_pipeline(
        image, annotations, pipeline, rng=random.Random(seed), force_all=True
    )


class TestBoxesFollowThePixels:
    """The property everything else depends on."""

    @pytest.mark.parametrize(
        "kind,params,tolerance",
        [
            (AugmentationKind.HORIZONTAL_FLIP, None, 1.0),
            (AugmentationKind.VERTICAL_FLIP, None, 1.0),
            (AugmentationKind.ROTATE_90, None, 1.0),
            (AugmentationKind.SCALE, {"min_factor": 1.7, "max_factor": 1.7}, 1.0),
            (AugmentationKind.SCALE, {"min_factor": 0.55, "max_factor": 0.55}, 1.0),
            (AugmentationKind.TRANSLATE, {"max_fraction": 0.15}, 1.0),
            (AugmentationKind.CROP, {"min_fraction": 0.75}, 1.0),
            (AugmentationKind.ROTATE, {"max_degrees": 20.0}, 4.0),
            (AugmentationKind.ROTATE, {"max_degrees": 45.0}, 4.0),
        ],
    )
    def test_transformed_box_matches_the_actual_pixels(
        self, kind: AugmentationKind, params: dict[str, float] | None, tolerance: float
    ) -> None:
        result = _run(kind, params)
        assert result.annotations, f"{kind.value} dropped the box entirely"

        actual = _measured_bounds(result.image)
        assert actual is not None, f"{kind.value} lost the marker from the image"

        claimed = result.annotations[0].bbox.to_list()
        worst = max(abs(a - b) for a, b in zip(claimed, actual))
        assert worst <= tolerance, (
            f"{kind.value}: box says {claimed} but the pixels are at {actual} "
            f"({worst:.1f}px out)"
        )

    @pytest.mark.parametrize("turns", [1, 2, 3])
    def test_every_quarter_turn(self, turns: int) -> None:
        from app.services.augmentation_service import apply_pipeline

        pipeline = AugmentationPipeline(
            enabled=True,
            min_visibility=0.0,
            ops=[AugmentationOp.create(AugmentationKind.ROTATE_90, probability=1.0)],
        )
        image, annotations = _scene()
        rng = random.Random(0)
        rng.choice = lambda _seq, t=turns: t  # type: ignore[method-assign]
        result = apply_pipeline(image, annotations, pipeline, rng=rng, force_all=True)

        actual = _measured_bounds(result.image)
        claimed = result.annotations[0].bbox.to_list()
        assert max(abs(a - b) for a, b in zip(claimed, actual)) <= 1.0

    def test_photometric_ops_leave_geometry_alone(self) -> None:
        for kind in (
            AugmentationKind.BRIGHTNESS,
            AugmentationKind.CONTRAST,
            AugmentationKind.GRAYSCALE,
            AugmentationKind.BLUR,
            AugmentationKind.NOISE,
            AugmentationKind.JPEG,
            AugmentationKind.GAMMA,
            AugmentationKind.SHARPEN,
            AugmentationKind.SATURATION,
        ):
            result = _run(kind)
            assert result.image.size == SIZE, f"{kind.value} changed the image size"
            assert result.annotations[0].bbox.to_list() == list(MARKER_BOX), (
                f"{kind.value} moved a box despite being photometric"
            )

    def test_geometric_classification_is_exhaustive(self) -> None:
        """Every op must declare whether it moves geometry."""
        for kind in AugmentationKind:
            assert isinstance(kind.is_geometric, bool)
            assert kind in OP_SPECS, f"{kind.value} has no spec"


class TestVisibility:
    def test_a_mostly_cropped_box_is_dropped(self) -> None:
        """A sliver teaches a detector the wrong extent, so it is not exported."""
        from app.services.augmentation_service import transform_boxes

        _image, annotations = _scene()
        # Shift the box almost entirely off the left edge.
        kept, dropped = transform_boxes(
            annotations,
            lambda x, y: (x - 260, y),
            SIZE,
            min_visibility=0.35,
        )
        assert kept == [] and dropped == 1

    def test_a_barely_clipped_box_survives_and_is_clipped(self) -> None:
        from app.services.augmentation_service import transform_boxes

        _image, annotations = _scene()
        kept, dropped = transform_boxes(
            annotations, lambda x, y: (x - 20, y), SIZE, min_visibility=0.35
        )
        assert dropped == 0 and len(kept) == 1
        assert kept[0].bbox.x1 >= 0.0

    def test_visibility_of_zero_keeps_everything(self) -> None:
        from app.services.augmentation_service import transform_boxes

        _image, annotations = _scene()
        kept, _dropped = transform_boxes(
            annotations, lambda x, y: (x - 200, y), SIZE, min_visibility=0.0
        )
        assert len(kept) == 1

    def test_boxless_annotations_pass_through(self) -> None:
        from app.services.augmentation_service import transform_boxes

        annotation = Annotation(fields={"label": "no box"})
        kept, dropped = transform_boxes(
            [annotation], lambda x, y: (x, y), SIZE, min_visibility=0.5
        )
        assert len(kept) == 1 and dropped == 0


class TestPipeline:
    def test_default_pipeline_is_off_and_conservative(self) -> None:
        """Augmentation must never happen because the user did not notice it."""
        pipeline = default_pipeline()
        assert not pipeline.enabled
        assert not pipeline.is_active
        for op in pipeline.active_ops:
            assert op.kind is not AugmentationKind.VERTICAL_FLIP
            assert op.kind is not AugmentationKind.HUE

    def test_output_count(self) -> None:
        pipeline = default_pipeline()
        assert pipeline.output_count(100) == 100  # disabled
        pipeline.enabled = True
        pipeline.variants_per_image = 3
        pipeline.keep_original = True
        assert pipeline.output_count(100) == 400
        pipeline.keep_original = False
        assert pipeline.output_count(100) == 300

    def test_variant_naming(self) -> None:
        pipeline = default_pipeline()
        assert pipeline.variant_name("image001", 2) == "image001_aug2"

    def test_a_broken_suffix_pattern_does_not_raise(self) -> None:
        pipeline = default_pipeline()
        pipeline.suffix_pattern = "_{nope}"
        assert pipeline.variant_name("x", 1) == "x_aug1"

    def test_params_fall_back_to_spec_defaults(self) -> None:
        op = AugmentationOp(kind=AugmentationKind.ROTATE)
        assert op.param("max_degrees") == OP_SPECS[AugmentationKind.ROTATE].params[
            "max_degrees"
        ][2]

    def test_probability_is_clamped(self) -> None:
        assert AugmentationOp(kind=AugmentationKind.BLUR, probability=5.0).probability == 1.0
        assert AugmentationOp(kind=AugmentationKind.BLUR, probability=-1.0).probability == 0.0

    def test_pipeline_survives_serialisation(self) -> None:
        pipeline = default_pipeline()
        pipeline.enabled = True
        pipeline.ops[0].params["nonsense"] = 3.0
        restored = AugmentationPipeline.model_validate(pipeline.model_dump(mode="json"))
        assert restored.enabled
        assert len(restored.ops) == len(pipeline.ops)
        assert restored.ops[0].kind is pipeline.ops[0].kind

    def test_seeded_runs_are_reproducible(self) -> None:
        from app.services.augmentation_service import AugmentationService

        pipeline = default_pipeline()
        pipeline.enabled = True
        pipeline.variants_per_image = 2
        image, annotations = _scene()

        first = AugmentationService(pipeline).variants(image, annotations, seed=7)
        second = AugmentationService(pipeline).variants(image, annotations, seed=7)

        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert a.image.size == b.image.size
            assert [x.bbox.to_list() if x.bbox else None for x in a.annotations] == [
                x.bbox.to_list() if x.bbox else None for x in b.annotations
            ]

    def test_variants_include_the_original_when_asked(self) -> None:
        from app.services.augmentation_service import AugmentationService

        pipeline = default_pipeline()
        pipeline.enabled = True
        pipeline.variants_per_image = 2
        pipeline.keep_original = True
        image, annotations = _scene()

        results = AugmentationService(pipeline).variants(image, annotations, seed=1)
        assert len(results) == 3
        assert results[0].is_original
        assert results[0].image.size == SIZE

    def test_an_inactive_pipeline_yields_only_the_original(self) -> None:
        from app.services.augmentation_service import AugmentationService

        image, annotations = _scene()
        results = AugmentationService(default_pipeline()).variants(image, annotations)
        assert len(results) == 1 and results[0].is_original

    def test_a_failing_operation_does_not_lose_the_image(self, monkeypatch: Any) -> None:
        """One broken op must not cost the whole variant."""
        from app.services import augmentation_service as module

        def explode(*_args: Any, **_kwargs: Any):
            raise RuntimeError("synthetic failure")

        monkeypatch.setitem(module._HANDLERS, AugmentationKind.BLUR, explode)
        result = _run(AugmentationKind.BLUR)
        assert result.image is not None
        assert result.annotations


class TestSourceSafety:
    def test_the_source_image_is_never_modified(self) -> None:
        from app.services.augmentation_service import apply_pipeline

        image, annotations = _scene()
        before = image.tobytes()

        pipeline = AugmentationPipeline(
            enabled=True,
            ops=[
                AugmentationOp.create(k, probability=1.0)
                for k in (
                    AugmentationKind.HORIZONTAL_FLIP,
                    AugmentationKind.BRIGHTNESS,
                    AugmentationKind.CUTOUT,
                )
            ],
        )
        apply_pipeline(image, annotations, pipeline, rng=random.Random(3), force_all=True)
        assert image.tobytes() == before, "the source image was mutated in place"

    def test_the_source_annotations_are_never_modified(self) -> None:
        from app.services.augmentation_service import apply_pipeline

        image, annotations = _scene()
        original = annotations[0].bbox.to_list()

        pipeline = AugmentationPipeline(
            enabled=True,
            ops=[AugmentationOp.create(AugmentationKind.HORIZONTAL_FLIP, probability=1.0)],
        )
        result = apply_pipeline(
            image, annotations, pipeline, rng=random.Random(1), force_all=True
        )
        assert annotations[0].bbox.to_list() == original
        assert result.annotations[0].bbox.to_list() != original
