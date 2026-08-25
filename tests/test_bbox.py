"""Bounding-box coordinate rules (spec section 12)."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.constants import MIN_BBOX_SIZE
from app.models.annotation import BBox


class TestConstruction:
    def test_from_sequence_preserves_canonical_order(self) -> None:
        box = BBox.from_sequence([100, 250, 400, 600])
        assert box.to_list() == [100.0, 250.0, 400.0, 600.0]

    def test_inverted_corners_are_normalised(self) -> None:
        """Dragging a box "backwards" must never store inverted coordinates."""
        box = BBox.from_sequence([400, 600, 100, 250])
        assert box.to_list() == [100.0, 250.0, 400.0, 600.0]
        assert box.width == 300 and box.height == 350

    def test_partial_inversion_is_normalised(self) -> None:
        assert BBox(x1=400, y1=250, x2=100, y2=600).to_list() == [100, 250, 400, 600]
        assert BBox(x1=100, y1=600, x2=400, y2=250).to_list() == [100, 250, 400, 600]

    def test_from_xywh(self) -> None:
        assert BBox.from_xywh(10, 20, 30, 40).to_list() == [10.0, 20.0, 40.0, 60.0]

    @pytest.mark.parametrize(
        "values",
        [
            [1, 2, 3],
            [1, 2, 3, 4, 5],
            [],
            "not a box",
            ["a", "b", "c", "d"],
            [1, 2, 3, None],
            [1, 2, 3, float("nan")],
            [1, 2, 3, float("inf")],
        ],
    )
    def test_invalid_input_is_rejected(self, values: object) -> None:
        with pytest.raises((ValueError, TypeError, ValidationError)):
            BBox.from_sequence(values)  # type: ignore[arg-type]

    def test_booleans_are_not_coordinates(self) -> None:
        """bool is an int subclass; silently accepting it would hide bugs."""
        with pytest.raises((ValueError, ValidationError)):
            BBox.from_sequence([True, 2, 3, 4])

    def test_string_numbers_are_accepted(self) -> None:
        """Imported JSON sometimes quotes numbers; coerce rather than reject."""
        assert BBox.from_sequence(["10", "20", "30", "40"]).to_list() == [10, 20, 30, 40]


class TestGeometry:
    def test_dimensions(self) -> None:
        box = BBox(x1=100, y1=250, x2=400, y2=600)
        assert box.width == 300
        assert box.height == 350
        assert box.area == 105000
        assert box.center == (250.0, 425.0)

    def test_to_xywh_round_trip(self) -> None:
        box = BBox(x1=5, y1=7, x2=25, y2=37)
        assert box.to_xywh() == [5.0, 7.0, 20.0, 30.0]
        assert BBox.from_xywh(*box.to_xywh()).to_list() == box.to_list()

    def test_degenerate_detection(self) -> None:
        assert BBox(x1=0, y1=0, x2=0.5, y2=100).is_degenerate()
        assert BBox(x1=0, y1=0, x2=100, y2=0.5).is_degenerate()
        assert not BBox(x1=0, y1=0, x2=100, y2=100).is_degenerate()

    def test_contains_point(self) -> None:
        box = BBox(x1=10, y1=10, x2=50, y2=50)
        assert box.contains_point(30, 30)
        assert box.contains_point(10, 10)
        assert not box.contains_point(9, 30)

    def test_translated_preserves_size(self) -> None:
        box = BBox(x1=10, y1=10, x2=50, y2=60).translated(5, -5)
        assert box.to_list() == [15.0, 5.0, 55.0, 55.0]

    def test_rounded(self) -> None:
        assert BBox(x1=1.234, y1=2.345, x2=3.456, y2=4.567).rounded(1).to_list() == [
            1.2, 2.3, 3.5, 4.6
        ]


class TestIoU:
    def test_identical_boxes(self) -> None:
        box = BBox(x1=0, y1=0, x2=10, y2=10)
        assert box.iou(BBox(x1=0, y1=0, x2=10, y2=10)) == pytest.approx(1.0)

    def test_disjoint_boxes(self) -> None:
        assert BBox(x1=0, y1=0, x2=10, y2=10).iou(BBox(x1=20, y1=20, x2=30, y2=30)) == 0.0

    def test_touching_edges_do_not_overlap(self) -> None:
        assert BBox(x1=0, y1=0, x2=10, y2=10).iou(BBox(x1=10, y1=0, x2=20, y2=10)) == 0.0

    def test_half_overlap(self) -> None:
        a = BBox(x1=0, y1=0, x2=10, y2=10)
        b = BBox(x1=5, y1=0, x2=15, y2=10)
        # intersection 50, union 150
        assert a.iou(b) == pytest.approx(1 / 3)

    def test_iou_is_symmetric(self) -> None:
        a = BBox(x1=0, y1=0, x2=10, y2=10)
        b = BBox(x1=3, y1=4, x2=12, y2=17)
        assert a.iou(b) == pytest.approx(b.iou(a))


class TestBounds:
    """``0 <= x1 < x2 <= width`` must hold after clamping (spec 12)."""

    def test_within_detects_overflow(self) -> None:
        assert BBox(x1=0, y1=0, x2=1920, y2=1080).is_within(1920, 1080)
        assert not BBox(x1=0, y1=0, x2=1921, y2=1080).is_within(1920, 1080)
        assert not BBox(x1=-1, y1=0, x2=100, y2=100).is_within(1920, 1080)

    def test_clamp_pulls_box_inside(self) -> None:
        clamped = BBox(x1=-50, y1=-10, x2=5000, y2=4000).clamped(1920, 1080)
        assert clamped.to_list() == [0.0, 0.0, 1920.0, 1080.0]
        assert clamped.is_within(1920, 1080)

    def test_clamp_keeps_interior_box_untouched(self) -> None:
        box = BBox(x1=100, y1=250, x2=400, y2=600)
        assert box.clamped(1920, 1080).to_list() == box.to_list()

    def test_clamp_of_fully_outside_box_stays_valid(self) -> None:
        """A box entirely past the right edge must still come back usable."""
        clamped = BBox(x1=3000, y1=3000, x2=3200, y2=3200).clamped(1920, 1080)
        assert clamped.is_within(1920, 1080)
        assert clamped.width >= MIN_BBOX_SIZE
        assert clamped.height >= MIN_BBOX_SIZE
        assert clamped.x1 < clamped.x2 and clamped.y1 < clamped.y2

    def test_clamp_never_produces_zero_area(self) -> None:
        for coords in ([0, 0, 0, 0], [1920, 1080, 1920, 1080], [-5, -5, -1, -1]):
            clamped = BBox.from_sequence(coords).clamped(1920, 1080)
            assert clamped.width >= MIN_BBOX_SIZE
            assert clamped.height >= MIN_BBOX_SIZE

    def test_clamp_handles_degenerate_image_size(self) -> None:
        clamped = BBox(x1=0, y1=0, x2=10, y2=10).clamped(0, 0)
        assert math.isfinite(clamped.x2) and clamped.x2 > clamped.x1


class TestSerialisation:
    def test_int_output_rounds(self) -> None:
        box = BBox(x1=10.4, y1=20.6, x2=30.5, y2=40.49)
        assert box.to_list(as_int=True) == [10, 21, 30, 40]
        assert all(isinstance(v, int) for v in box.to_list(as_int=True))

    def test_float_output_preserves_precision(self) -> None:
        assert BBox(x1=10.25, y1=0, x2=30, y2=40).to_list()[0] == 10.25

    def test_zoom_independence(self) -> None:
        """Rendering scale must never touch stored coordinates (spec 12)."""
        box = BBox.from_sequence([100, 250, 400, 600])
        original = box.to_list()
        for _ in range(5):
            # Simulating what the view does: transform for display only.
            _ = [v * 3.7 for v in box.to_list()]
        assert box.to_list() == original
