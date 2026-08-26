"""Applies an augmentation pipeline to an image and its annotations.

The whole point of this module is the second half of that sentence. Augmenting
pixels is easy; the part that decides whether the exported dataset is usable or
poisoned is whether the bounding boxes move with them. Every geometric
operation here therefore returns both a new image *and* a transformed copy of
the annotations, and the two are derived from the same numbers.

Boxes that a crop or a translation pushed mostly out of frame are dropped
rather than clipped to a sliver: a box holding 5% of an object teaches a
detector the wrong extent.
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from app.models.annotation import Annotation, BBox
from app.models.augmentation import (
    AugmentationKind,
    AugmentationOp,
    AugmentationPipeline,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "AugmentationResult",
    "AugmentationService",
    "apply_pipeline",
    "transform_boxes",
]


@dataclass(slots=True)
class AugmentationResult:
    """One augmented variant."""

    image: Image.Image
    annotations: list[Annotation]
    applied: list[str] = field(default_factory=list)
    dropped_boxes: int = 0
    variant_index: int = 0

    @property
    def is_original(self) -> bool:
        return self.variant_index == 0

    def describe(self) -> str:
        if self.is_original:
            return "original"
        if not self.applied:
            return "no operations fired"
        text = ", ".join(self.applied)
        if self.dropped_boxes:
            text += f" ({self.dropped_boxes} box(es) dropped)"
        return text


# ---------------------------------------------------------------------------
# Box geometry
# ---------------------------------------------------------------------------


def transform_boxes(
    annotations: Sequence[Annotation],
    mapper: Callable[[float, float], tuple[float, float]],
    new_size: tuple[int, int],
    *,
    min_visibility: float,
) -> tuple[list[Annotation], int]:
    """Map every box through ``mapper`` and re-fit it to the new image.

    ``mapper`` takes a point in the source image and returns where that point
    lands in the result. All four corners are mapped and an upright rectangle
    is fitted around them, which is the only correct answer once a rotation is
    involved: an axis-aligned box cannot represent a rotated one, so it grows
    to contain it.

    Returns the surviving annotations and how many were dropped for falling
    below ``min_visibility``.
    """
    width, height = new_size
    kept: list[Annotation] = []
    dropped = 0

    for annotation in annotations:
        if annotation.bbox is None:
            kept.append(annotation.model_copy(deep=True))
            continue

        box = annotation.bbox
        corners = [
            mapper(box.x1, box.y1),
            mapper(box.x2, box.y1),
            mapper(box.x2, box.y2),
            mapper(box.x1, box.y2),
        ]
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        mapped = BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))
        mapped_area = mapped.area

        clipped = BBox(
            x1=min(max(0.0, mapped.x1), float(width)),
            y1=min(max(0.0, mapped.y1), float(height)),
            x2=min(max(0.0, mapped.x2), float(width)),
            y2=min(max(0.0, mapped.y2), float(height)),
        )

        # Visibility is measured against the box *after* mapping, not against
        # the original: a scale-up should not make everything look occluded.
        visible = (clipped.area / mapped_area) if mapped_area > 0 else 0.0
        if visible < min_visibility or clipped.is_degenerate():
            dropped += 1
            continue

        clone = annotation.model_copy(deep=True)
        clone.bbox = clipped
        kept.append(clone)

    return kept, dropped


def _identity_annotations(annotations: Sequence[Annotation]) -> list[Annotation]:
    return [annotation.model_copy(deep=True) for annotation in annotations]


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------
#
# Each returns ``(image, mapper | None)``. A ``None`` mapper means the
# operation was photometric and the boxes are already correct.

_Mapper = Callable[[float, float], tuple[float, float]]


def _op_horizontal_flip(image: Image.Image, op: AugmentationOp, rng: random.Random):
    width = image.width
    flipped = ImageOps.mirror(image)
    return flipped, lambda x, y: (width - x, y)


def _op_vertical_flip(image: Image.Image, op: AugmentationOp, rng: random.Random):
    height = image.height
    flipped = ImageOps.flip(image)
    return flipped, lambda x, y: (x, height - y)


def _op_rotate_90(image: Image.Image, op: AugmentationOp, rng: random.Random):
    turns = rng.choice((1, 2, 3))
    width, height = image.size
    rotated = image.rotate(90 * turns, expand=True)

    # PIL rotates counter-clockwise. Worked through in image coordinates
    # (origin top-left, y increasing downward) for each quarter turn.
    if turns == 1:
        mapper: _Mapper = lambda x, y: (y, width - x)
    elif turns == 2:
        mapper = lambda x, y: (width - x, height - y)
    else:
        mapper = lambda x, y: (height - y, x)
    return rotated, mapper


def _op_rotate(image: Image.Image, op: AugmentationOp, rng: random.Random):
    limit = max(0.0, op.param("max_degrees"))
    angle = rng.uniform(-limit, limit)
    if abs(angle) < 1e-3:
        return image, None

    width, height = image.size
    rotated = image.rotate(
        angle, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0)
    )
    new_width, new_height = rotated.size

    theta = math.radians(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cx, cy = width / 2.0, height / 2.0
    ncx, ncy = new_width / 2.0, new_height / 2.0

    def mapper(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - cx, y - cy
        return (dx * cos_t + dy * sin_t + ncx, -dx * sin_t + dy * cos_t + ncy)

    return rotated, mapper


def _op_scale(image: Image.Image, op: AugmentationOp, rng: random.Random):
    low = max(0.05, op.param("min_factor"))
    high = max(low, op.param("max_factor"))
    factor = rng.uniform(low, high)
    if abs(factor - 1.0) < 1e-3:
        return image, None

    new_size = (
        max(1, int(round(image.width * factor))),
        max(1, int(round(image.height * factor))),
    )
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    # Use the achieved size, not the requested factor: rounding to whole
    # pixels would otherwise drift the boxes on small images.
    sx = new_size[0] / image.width
    sy = new_size[1] / image.height
    return resized, lambda x, y: (x * sx, y * sy)


def _op_translate(image: Image.Image, op: AugmentationOp, rng: random.Random):
    fraction = max(0.0, op.param("max_fraction"))
    dx = int(round(rng.uniform(-fraction, fraction) * image.width))
    dy = int(round(rng.uniform(-fraction, fraction) * image.height))
    if dx == 0 and dy == 0:
        return image, None

    shifted = image.transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, -dx, 0, 1, -dy),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    return shifted, lambda x, y: (x + dx, y + dy)


def _op_crop(image: Image.Image, op: AugmentationOp, rng: random.Random):
    fraction = min(0.99, max(0.05, op.param("min_fraction")))
    scale = rng.uniform(fraction, 1.0)
    new_width = max(1, int(round(image.width * scale)))
    new_height = max(1, int(round(image.height * scale)))
    left = rng.randint(0, max(0, image.width - new_width))
    top = rng.randint(0, max(0, image.height - new_height))
    cropped = image.crop((left, top, left + new_width, top + new_height))
    return cropped, lambda x, y: (x - left, y - top)


# -- photometric -------------------------------------------------------------


def _jitter(rng: random.Random, amount: float) -> float:
    """A random enhancement factor within ``1 ± amount``."""
    return 1.0 + rng.uniform(-amount, amount)


def _op_brightness(image: Image.Image, op: AugmentationOp, rng: random.Random):
    return ImageEnhance.Brightness(image).enhance(_jitter(rng, op.param("amount"))), None


def _op_contrast(image: Image.Image, op: AugmentationOp, rng: random.Random):
    return ImageEnhance.Contrast(image).enhance(_jitter(rng, op.param("amount"))), None


def _op_saturation(image: Image.Image, op: AugmentationOp, rng: random.Random):
    return ImageEnhance.Color(image).enhance(_jitter(rng, op.param("amount"))), None


def _op_sharpen(image: Image.Image, op: AugmentationOp, rng: random.Random):
    return ImageEnhance.Sharpness(image).enhance(1.0 + rng.uniform(0, op.param("amount"))), None


def _op_hue(image: Image.Image, op: AugmentationOp, rng: random.Random):
    shift = rng.uniform(-op.param("amount"), op.param("amount"))
    if abs(shift) < 1e-4:
        return image, None
    hsv = image.convert("HSV")
    channels = list(hsv.split())
    offset = int(shift * 255) % 256
    channels[0] = channels[0].point(lambda value: (value + offset) % 256)
    return Image.merge("HSV", tuple(channels)).convert("RGB"), None


def _op_gamma(image: Image.Image, op: AugmentationOp, rng: random.Random):
    gamma = max(0.1, _jitter(rng, op.param("amount")))
    table = [min(255, int(round(((i / 255.0) ** (1.0 / gamma)) * 255))) for i in range(256)]
    channels = len(image.getbands())
    return image.point(table * channels), None


def _op_grayscale(image: Image.Image, op: AugmentationOp, rng: random.Random):
    return ImageOps.grayscale(image).convert("RGB"), None


def _op_blur(image: Image.Image, op: AugmentationOp, rng: random.Random):
    radius = rng.uniform(0.3, max(0.3, op.param("max_radius")))
    return image.filter(ImageFilter.GaussianBlur(radius)), None


def _op_noise(image: Image.Image, op: AugmentationOp, rng: random.Random):
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        return image, None
    sigma = max(1.0, op.param("amount"))
    array = np.asarray(image, dtype=np.int16)
    generator = np.random.default_rng(rng.randrange(1 << 32))
    noise = generator.normal(0.0, sigma, array.shape)
    noisy = np.clip(array + noise, 0, 255).astype("uint8")
    return Image.fromarray(noisy, mode=image.mode), None


def _op_jpeg(image: Image.Image, op: AugmentationOp, rng: random.Random):
    quality = int(rng.uniform(max(5.0, op.param("min_quality")), 95.0))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as reopened:
        return reopened.convert(image.mode), None


def _op_cutout(image: Image.Image, op: AugmentationOp, rng: random.Random):
    from PIL import ImageDraw

    result = image.copy()
    draw = ImageDraw.Draw(result)
    count = max(1, int(op.param("count")))
    fraction = max(0.01, op.param("size_fraction"))
    for _ in range(count):
        patch_w = max(1, int(image.width * rng.uniform(fraction * 0.5, fraction)))
        patch_h = max(1, int(image.height * rng.uniform(fraction * 0.5, fraction)))
        left = rng.randint(0, max(0, image.width - patch_w))
        top = rng.randint(0, max(0, image.height - patch_h))
        grey = rng.randint(96, 160)
        draw.rectangle(
            [left, top, left + patch_w, top + patch_h], fill=(grey, grey, grey)
        )
    return result, None


_HANDLERS: dict[AugmentationKind, Callable] = {
    AugmentationKind.HORIZONTAL_FLIP: _op_horizontal_flip,
    AugmentationKind.VERTICAL_FLIP: _op_vertical_flip,
    AugmentationKind.ROTATE_90: _op_rotate_90,
    AugmentationKind.ROTATE: _op_rotate,
    AugmentationKind.SCALE: _op_scale,
    AugmentationKind.TRANSLATE: _op_translate,
    AugmentationKind.CROP: _op_crop,
    AugmentationKind.BRIGHTNESS: _op_brightness,
    AugmentationKind.CONTRAST: _op_contrast,
    AugmentationKind.SATURATION: _op_saturation,
    AugmentationKind.HUE: _op_hue,
    AugmentationKind.GAMMA: _op_gamma,
    AugmentationKind.GRAYSCALE: _op_grayscale,
    AugmentationKind.BLUR: _op_blur,
    AugmentationKind.SHARPEN: _op_sharpen,
    AugmentationKind.NOISE: _op_noise,
    AugmentationKind.JPEG: _op_jpeg,
    AugmentationKind.CUTOUT: _op_cutout,
}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def apply_pipeline(
    image: Image.Image,
    annotations: Sequence[Annotation],
    pipeline: AugmentationPipeline,
    *,
    rng: random.Random | None = None,
    variant_index: int = 1,
    force_all: bool = False,
) -> AugmentationResult:
    """Run one variant of ``pipeline`` over ``image`` and its annotations.

    ``force_all`` ignores each operation's probability and applies every
    enabled one, which is what the preview uses so the user can see the effect
    of what they just enabled.
    """
    rng = rng or random.Random()
    working = image.convert("RGB") if image.mode not in ("RGB", "L") else image.copy()
    current = _identity_annotations(annotations)
    applied: list[str] = []
    dropped_total = 0

    for op in pipeline.active_ops:
        if not force_all and rng.random() > op.probability:
            continue
        handler = _HANDLERS.get(op.kind)
        if handler is None:  # pragma: no cover - registry is exhaustive
            continue
        try:
            result, mapper = handler(working, op, rng)
        except Exception as exc:  # noqa: BLE001 - one bad op must not lose the image
            logger.warning("augmentation %s failed: %s", op.kind.value, exc)
            continue

        if result is None:
            continue
        working = result
        applied.append(op.spec.label)

        if mapper is not None:
            current, dropped = transform_boxes(
                current,
                mapper,
                working.size,
                min_visibility=pipeline.min_visibility,
            )
            dropped_total += dropped

    return AugmentationResult(
        image=working,
        annotations=current,
        applied=applied,
        dropped_boxes=dropped_total,
        variant_index=variant_index,
    )


class AugmentationService:
    """Generates augmented variants for preview and for export."""

    def __init__(self, pipeline: AugmentationPipeline | None = None) -> None:
        self._pipeline = pipeline or AugmentationPipeline()

    @property
    def pipeline(self) -> AugmentationPipeline:
        return self._pipeline

    def set_pipeline(self, pipeline: AugmentationPipeline) -> None:
        self._pipeline = pipeline

    def preview(
        self,
        image: Image.Image,
        annotations: Sequence[Annotation],
        *,
        seed: int | None = None,
        force_all: bool = True,
    ) -> AugmentationResult:
        """A single deterministic variant, for the editor's before/after view."""
        rng = random.Random(seed if seed is not None else 0)
        return apply_pipeline(
            image, annotations, self._pipeline, rng=rng, force_all=force_all
        )

    def variants(
        self,
        image: Image.Image,
        annotations: Sequence[Annotation],
        *,
        seed: int | None = None,
    ) -> list[AugmentationResult]:
        """Every output for one source image, original included when asked.

        The seed is derived per image by the caller so that a re-run of the
        same export reproduces the same dataset.
        """
        pipeline = self._pipeline
        results: list[AugmentationResult] = []

        if pipeline.keep_original or not pipeline.is_active:
            results.append(
                AugmentationResult(
                    image=image,
                    annotations=_identity_annotations(annotations),
                    applied=[],
                    variant_index=0,
                )
            )
        if not pipeline.is_active:
            return results

        base_seed = seed if seed is not None else pipeline.seed
        for index in range(1, pipeline.variants_per_image + 1):
            rng = random.Random(
                None if base_seed is None else base_seed * 1000 + index
            )
            results.append(
                apply_pipeline(
                    image, annotations, pipeline, rng=rng, variant_index=index
                )
            )
        return results
