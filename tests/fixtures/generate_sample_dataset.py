#!/usr/bin/env python3
"""Regenerate the on-disk sample dataset used for manual testing.

The generated tree is deliberately *not* committed -- it is ~650 KB of binary
images that no unit test depends on (each test builds what it needs under
``tmp_path``). It exists so the application can be exercised by hand against
data that covers the awkward cases: images with no sidecar JSON, a manifest
layout, a corrupt image and a malformed annotation file.

Run from the repository root::

    python tests/fixtures/generate_sample_dataset.py

The output is reproducible: the RNG is seeded, so a regenerated tree matches
what anyone else gets.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover - dependency guidance
    sys.exit(
        "Pillow is required. Activate the virtual environment and run:\n"
        "    pip install -r requirements-dev.txt"
    )

SEED = 7
IMAGE_COUNT = 12

#: Images from this index onward deliberately get no sidecar JSON, so that the
#: importer's "missing annotations is not an error" path is exercised.
FIRST_UNPAIRED = 11

LABELS = ("ObjectTypeA", "ObjectTypeB", "ObjectTypeC", "Unknown")
AUTHENTICITY = ("Genuine", "Synthetic", "Uncertain")
CONFIDENCE = ("High", "Medium", "Low", "Zero")
SIZES = ((1920, 1080), (1280, 960), (800, 600), (2400, 1600))


def _scene(width: int, height: int, rng: random.Random) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new(
        "RGB",
        (width, height),
        (rng.randint(30, 80), rng.randint(40, 90), rng.randint(50, 110)),
    )
    draw = ImageDraw.Draw(image)
    for x in range(0, width, 120):
        draw.line([(x, 0), (x, height)], fill=(70, 80, 95), width=1)
    return image, draw


def _record(x1: int, y1: int, x2: int, y2: int, index: int, rng: random.Random) -> dict[str, Any]:
    """One annotation in the exact shape the project brief documents."""
    return {
        "bbox": [x1, y1, x2, y2],
        "label": rng.choice(LABELS),
        "authenticity": rng.choice(AUTHENTICITY),
        "confidence": rng.choice(CONFIDENCE),
        "real_score": rng.randint(0, 3),
        "decoy_score": rng.randint(0, 3),
        "checklist_reasoning": {
            f"q{k}_feature_{chr(96 + k)}": rng.randint(0, 1) for k in range(1, 7)
        },
        "reasoning": (
            f"Object {index} appears consistent with the surrounding surface "
            "texture; edges show no resampling artefacts."
        ),
        "scores": {
            "class_a_score": round(rng.random(), 3),
            "class_b_score": round(rng.random(), 3),
        },
    }


def generate(root: Path, *, force: bool = False) -> None:
    if root.exists():
        if not force:
            sys.exit(
                f"{root} already exists. Re-run with --force to replace it."
            )
        shutil.rmtree(root)

    rng = random.Random(SEED)
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir(parents=True)

    # -- the main paired set -------------------------------------------------
    for index in range(1, IMAGE_COUNT + 1):
        width, height = rng.choice(SIZES)
        image, draw = _scene(width, height, rng)
        records: list[dict[str, Any]] = []

        for object_index in range(rng.randint(0, 3)):
            box_w = rng.randint(80, int(width * 0.3))
            box_h = rng.randint(80, int(height * 0.3))
            x1 = rng.randint(0, width - box_w)
            y1 = rng.randint(0, height - box_h)
            colour = (
                rng.randint(150, 255), rng.randint(120, 220), rng.randint(60, 160)
            )
            draw.rectangle([x1, y1, x1 + box_w, y1 + box_h], outline=colour, width=4)
            records.append(
                _record(x1, y1, x1 + box_w, y1 + box_h, object_index + 1, rng)
            )

        name = f"image{index:03d}"
        image.save(root / "images" / f"{name}.jpg", quality=88)
        if index < FIRST_UNPAIRED:
            (root / "annotations" / f"{name}.json").write_text(
                json.dumps(records, indent=2), encoding="utf-8"
            )

    # -- sidecar JSON living beside its image, plus an unknown field ---------
    paired = root / "paired"
    paired.mkdir()
    Image.new("RGB", (640, 480), (90, 60, 60)).save(paired / "pair001.jpg")
    (paired / "pair001.json").write_text(
        json.dumps(
            [
                {
                    "bbox": [10, 10, 200, 200],
                    "label": "ObjectTypeA",
                    "custom_unknown_field": "surprise!",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    # -- a manifest-style dataset -------------------------------------------
    manifest_root = root / "manifest_form"
    (manifest_root / "images").mkdir(parents=True)
    entries = []
    for index in range(1, 4):
        name = f"m{index:03d}.png"
        Image.new("RGB", (500, 400), (40, 70, 40)).save(manifest_root / "images" / name)
        entries.append(
            {
                "image": f"images/{name}",
                "annotations": [
                    {"bbox": [5, 5, 100, 100], "label": "ObjectTypeB", "novel_field": index * 1.5}
                ],
            }
        )
    (manifest_root / "dataset.json").write_text(
        json.dumps({"images": entries}, indent=2), encoding="utf-8"
    )

    # -- deliberately broken input ------------------------------------------
    broken = root / "broken"
    broken.mkdir()
    (broken / "corrupt.jpg").write_bytes(b"this is definitely not a jpeg")
    Image.new("RGB", (300, 300), (10, 10, 10)).save(broken / "ok.png")
    (broken / "ok.json").write_text('{"bbox": [1,2,3, }  <- broken', encoding="utf-8")

    files = sum(1 for path in root.rglob("*") if path.is_file())
    print(f"Generated {files} files under {root}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_dataset",
        help="where to write the dataset (default: alongside this script)",
    )
    parser.add_argument(
        "--force", action="store_true", help="replace an existing dataset"
    )
    args = parser.parse_args()
    generate(args.root, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
