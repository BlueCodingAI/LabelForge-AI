"""Image augmentation pipeline.

A pipeline is data, exactly like the schema: the user assembles it, it is saved
with the project, and the export service replays it to produce extra training
variants.

The rule that governs every operation here: **a transform that moves pixels
must move the bounding boxes with them.** An augmented image whose boxes still
describe the original is worse than no augmentation at all -- it silently
poisons the dataset it was meant to enlarge. Operations are therefore split
into two kinds, and :attr:`AugmentationKind.is_geometric` is what the service
keys off.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "AugmentationKind",
    "AugmentationOp",
    "AugmentationPipeline",
    "OpSpec",
    "OP_SPECS",
    "default_pipeline",
]


class AugmentationKind(str, Enum):
    """The operations the augmentation service can apply."""

    # -- geometric: these move pixels, so they move boxes too ---------------
    HORIZONTAL_FLIP = "horizontal_flip"
    VERTICAL_FLIP = "vertical_flip"
    ROTATE_90 = "rotate_90"
    ROTATE = "rotate"
    SCALE = "scale"
    TRANSLATE = "translate"
    CROP = "crop"

    # -- photometric: pixel values only, geometry untouched -----------------
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    SATURATION = "saturation"
    HUE = "hue"
    GAMMA = "gamma"
    GRAYSCALE = "grayscale"
    BLUR = "blur"
    SHARPEN = "sharpen"
    NOISE = "noise"
    JPEG = "jpeg"
    CUTOUT = "cutout"

    @property
    def is_geometric(self) -> bool:
        """True when the operation changes where objects are.

        The augmentation service uses this to decide whether the annotations
        need transforming; getting it wrong is how a dataset ends up with
        boxes that no longer match the picture.
        """
        return self in _GEOMETRIC

    @property
    def label(self) -> str:
        return OP_SPECS[self].label

    @property
    def description(self) -> str:
        return OP_SPECS[self].description


_GEOMETRIC: Final[frozenset[AugmentationKind]] = frozenset(
    {
        AugmentationKind.HORIZONTAL_FLIP,
        AugmentationKind.VERTICAL_FLIP,
        AugmentationKind.ROTATE_90,
        AugmentationKind.ROTATE,
        AugmentationKind.SCALE,
        AugmentationKind.TRANSLATE,
        AugmentationKind.CROP,
    }
)


class OpSpec(BaseModel):
    """Static description of one operation: its label and tunable ranges.

    Drives the augmentation editor's UI so that adding an operation does not
    mean writing another dialog.
    """

    model_config = ConfigDict(frozen=True)

    kind: AugmentationKind
    label: str
    description: str

    #: ``{name: (minimum, maximum, default, step)}`` for each tunable value.
    params: dict[str, tuple[float, float, float, float]] = Field(default_factory=dict)

    #: Warning shown in the editor for operations that need thought.
    caution: str = ""

    @property
    def is_geometric(self) -> bool:
        return self.kind.is_geometric


def _spec(
    kind: AugmentationKind,
    label: str,
    description: str,
    params: dict[str, tuple[float, float, float, float]] | None = None,
    caution: str = "",
) -> OpSpec:
    return OpSpec(
        kind=kind,
        label=label,
        description=description,
        params=params or {},
        caution=caution,
    )


#: Every operation, with the ranges the editor offers.
OP_SPECS: Final[dict[AugmentationKind, OpSpec]] = {
    AugmentationKind.HORIZONTAL_FLIP: _spec(
        AugmentationKind.HORIZONTAL_FLIP,
        "Horizontal flip",
        "Mirror left to right. Boxes are mirrored with the image.",
        caution=(
            "Avoid when left/right is part of the label, for example a class "
            "that distinguishes a left hand from a right hand."
        ),
    ),
    AugmentationKind.VERTICAL_FLIP: _spec(
        AugmentationKind.VERTICAL_FLIP,
        "Vertical flip",
        "Mirror top to bottom.",
        caution="Rarely realistic for photographs of upright scenes.",
    ),
    AugmentationKind.ROTATE_90: _spec(
        AugmentationKind.ROTATE_90,
        "Rotate 90°",
        "Quarter turn, chosen at random. Lossless: no interpolation, no padding.",
    ),
    AugmentationKind.ROTATE: _spec(
        AugmentationKind.ROTATE,
        "Rotate",
        "Rotate by a random angle within the limit. The canvas grows to fit.",
        {"max_degrees": (1.0, 180.0, 15.0, 1.0)},
        caution=(
            "A rotated box is re-fitted as an upright rectangle, so it grows "
            "slightly around a diagonal object."
        ),
    ),
    AugmentationKind.SCALE: _spec(
        AugmentationKind.SCALE,
        "Scale",
        "Resize by a random factor within the range.",
        {"min_factor": (0.25, 1.0, 0.85, 0.05), "max_factor": (1.0, 4.0, 1.15, 0.05)},
    ),
    AugmentationKind.TRANSLATE: _spec(
        AugmentationKind.TRANSLATE,
        "Translate",
        "Shift the image, as a fraction of its size.",
        {"max_fraction": (0.01, 0.5, 0.1, 0.01)},
    ),
    AugmentationKind.CROP: _spec(
        AugmentationKind.CROP,
        "Random crop",
        "Keep a random window of the image.",
        {"min_fraction": (0.3, 0.99, 0.8, 0.01)},
        caution="Boxes cropped below the visibility threshold are dropped.",
    ),
    AugmentationKind.BRIGHTNESS: _spec(
        AugmentationKind.BRIGHTNESS,
        "Brightness",
        "Lighten or darken.",
        {"amount": (0.0, 0.9, 0.25, 0.05)},
    ),
    AugmentationKind.CONTRAST: _spec(
        AugmentationKind.CONTRAST,
        "Contrast",
        "Increase or reduce contrast.",
        {"amount": (0.0, 0.9, 0.25, 0.05)},
    ),
    AugmentationKind.SATURATION: _spec(
        AugmentationKind.SATURATION,
        "Saturation",
        "Strengthen or wash out colour.",
        {"amount": (0.0, 0.9, 0.3, 0.05)},
    ),
    AugmentationKind.HUE: _spec(
        AugmentationKind.HUE,
        "Hue shift",
        "Rotate colours around the colour wheel.",
        {"amount": (0.0, 0.5, 0.05, 0.01)},
        caution="Distorts colour-dependent classes; keep the amount small.",
    ),
    AugmentationKind.GAMMA: _spec(
        AugmentationKind.GAMMA,
        "Gamma",
        "Adjust mid-tones without clipping highlights.",
        {"amount": (0.0, 0.8, 0.3, 0.05)},
    ),
    AugmentationKind.GRAYSCALE: _spec(
        AugmentationKind.GRAYSCALE,
        "Grayscale",
        "Drop colour entirely.",
    ),
    AugmentationKind.BLUR: _spec(
        AugmentationKind.BLUR,
        "Blur",
        "Gaussian blur, simulating focus loss.",
        {"max_radius": (0.5, 8.0, 2.0, 0.5)},
    ),
    AugmentationKind.SHARPEN: _spec(
        AugmentationKind.SHARPEN,
        "Sharpen",
        "Increase local contrast at edges.",
        {"amount": (0.1, 3.0, 1.0, 0.1)},
    ),
    AugmentationKind.NOISE: _spec(
        AugmentationKind.NOISE,
        "Sensor noise",
        "Add Gaussian noise, simulating a higher ISO.",
        {"amount": (1.0, 60.0, 12.0, 1.0)},
    ),
    AugmentationKind.JPEG: _spec(
        AugmentationKind.JPEG,
        "JPEG artefacts",
        "Re-encode at a low quality to introduce compression artefacts.",
        {"min_quality": (5.0, 95.0, 45.0, 5.0)},
    ),
    AugmentationKind.CUTOUT: _spec(
        AugmentationKind.CUTOUT,
        "Cutout",
        "Erase random rectangles, teaching the model to cope with occlusion.",
        {"count": (1.0, 8.0, 2.0, 1.0), "size_fraction": (0.02, 0.4, 0.12, 0.01)},
        caution="Boxes are left untouched; a patch may cover an annotated object.",
    ),
}


class AugmentationOp(BaseModel):
    """One configured operation in a pipeline."""

    model_config = ConfigDict(validate_assignment=True)

    kind: AugmentationKind
    enabled: bool = True

    #: Chance of being applied to any given variant.
    probability: float = 0.5

    #: Tunable values; missing keys fall back to the spec's default.
    params: dict[str, float] = Field(default_factory=dict)

    @field_validator("probability")
    @classmethod
    def _clamp_probability(cls, value: float) -> float:
        return min(1.0, max(0.0, float(value)))

    @property
    def spec(self) -> OpSpec:
        return OP_SPECS[self.kind]

    @property
    def is_geometric(self) -> bool:
        return self.kind.is_geometric

    def param(self, name: str) -> float:
        """A parameter value, falling back to the operation's default."""
        if name in self.params:
            return float(self.params[name])
        spec = self.spec.params.get(name)
        return float(spec[2]) if spec else 0.0

    def describe(self) -> str:
        parts = [self.spec.label]
        if self.spec.params:
            values = ", ".join(
                f"{name}={self.param(name):g}" for name in self.spec.params
            )
            parts.append(f"({values})")
        parts.append(f"p={self.probability:g}")
        return " ".join(parts)

    @classmethod
    def create(cls, kind: AugmentationKind, **overrides: Any) -> "AugmentationOp":
        """An operation pre-filled with its spec defaults."""
        spec = OP_SPECS[kind]
        params = {name: bounds[2] for name, bounds in spec.params.items()}
        params.update(overrides.pop("params", {}))
        return cls(kind=kind, params=params, **overrides)


class AugmentationPipeline(BaseModel):
    """An ordered set of operations plus how many variants to produce."""

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = False
    ops: list[AugmentationOp] = Field(default_factory=list)

    #: Augmented copies generated per source image.
    variants_per_image: int = 1

    #: Emit the untouched image as well. Almost always wanted: augmentation is
    #: meant to enlarge a dataset, not replace it.
    keep_original: bool = True

    #: A box must retain at least this fraction of its original area after a
    #: geometric operation to survive. A sliver left by a crop is not a usable
    #: training example and teaches the model the wrong extent.
    min_visibility: float = 0.35

    #: Fixed seed for reproducible runs. ``None`` means a fresh random stream.
    seed: int | None = None

    #: Suffix pattern for generated files; ``{index}`` is the variant number.
    suffix_pattern: str = "_aug{index}"

    @field_validator("variants_per_image")
    @classmethod
    def _sane_variants(cls, value: int) -> int:
        return min(50, max(1, int(value)))

    @field_validator("min_visibility")
    @classmethod
    def _clamp_visibility(cls, value: float) -> float:
        return min(1.0, max(0.0, float(value)))

    @property
    def active_ops(self) -> list[AugmentationOp]:
        return [op for op in self.ops if op.enabled]

    @property
    def is_active(self) -> bool:
        """True when the pipeline would actually change anything."""
        return self.enabled and bool(self.active_ops)

    @property
    def has_geometric_ops(self) -> bool:
        return any(op.is_geometric for op in self.active_ops)

    def variant_name(self, stem: str, index: int) -> str:
        """Filename stem for variant ``index`` (1-based)."""
        try:
            suffix = self.suffix_pattern.format(index=index)
        except (KeyError, IndexError, ValueError):
            suffix = f"_aug{index}"
        return f"{stem}{suffix}"

    def output_count(self, image_count: int) -> int:
        """How many images an export would write."""
        if not self.is_active:
            return image_count
        per_image = self.variants_per_image + (1 if self.keep_original else 0)
        return image_count * per_image

    def describe(self) -> str:
        if not self.is_active:
            return "No augmentation"
        names = ", ".join(op.spec.label for op in self.active_ops)
        original = " + original" if self.keep_original else ""
        return (
            f"{len(self.active_ops)} operation(s): {names} · "
            f"{self.variants_per_image} variant(s) per image{original}"
        )


def default_pipeline() -> AugmentationPipeline:
    """A conservative starting pipeline.

    Only operations that are safe for a generic object-detection dataset are
    enabled: a horizontal flip and mild photometric jitter. Anything that could
    change the meaning of a label -- vertical flips, large rotations, hue
    shifts -- is present but switched off, so the choice is deliberate.
    """
    return AugmentationPipeline(
        enabled=False,
        variants_per_image=2,
        ops=[
            AugmentationOp.create(AugmentationKind.HORIZONTAL_FLIP, probability=0.5),
            AugmentationOp.create(AugmentationKind.BRIGHTNESS, probability=0.5),
            AugmentationOp.create(AugmentationKind.CONTRAST, probability=0.5),
            AugmentationOp.create(AugmentationKind.SCALE, probability=0.3),
            AugmentationOp.create(AugmentationKind.ROTATE, probability=0.3, enabled=False),
            AugmentationOp.create(AugmentationKind.CROP, probability=0.3, enabled=False),
            AugmentationOp.create(AugmentationKind.BLUR, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.NOISE, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.JPEG, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.GRAYSCALE, probability=0.1, enabled=False),
            AugmentationOp.create(AugmentationKind.SATURATION, probability=0.3, enabled=False),
            AugmentationOp.create(AugmentationKind.HUE, probability=0.15, enabled=False),
            AugmentationOp.create(AugmentationKind.GAMMA, probability=0.3, enabled=False),
            AugmentationOp.create(AugmentationKind.SHARPEN, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.CUTOUT, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.VERTICAL_FLIP, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.ROTATE_90, probability=0.2, enabled=False),
            AugmentationOp.create(AugmentationKind.TRANSLATE, probability=0.3, enabled=False),
        ],
    )
