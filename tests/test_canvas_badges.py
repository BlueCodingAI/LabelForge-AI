"""Canvas label badges.

Badges are drawn by the *view*, not by each box item. That is not a style
choice: an item may only paint within its own ``boundingRect``, and a badge is
positioned in device space so it can land anywhere in the viewport. Painting it
from the item left stale pixels behind on every drag, because Qt never
invalidated the region the badge had actually covered.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.models.annotation import Annotation, BBox


@pytest.fixture
def canvas(qapp: Any, theme: Any) -> Any:
    from PyQt6.QtGui import QColor, QPixmap

    from app.ui.widgets.canvas import ImageCanvas

    view = ImageCanvas(theme.tokens)
    view.resize(900, 700)
    pixmap = QPixmap(1600, 1200)
    pixmap.fill(QColor("#334455"))
    view.set_image(pixmap)
    return view


def _annotation(x1: float, y1: float, x2: float, y2: float, label: str) -> Annotation:
    return Annotation(
        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
        fields={"label": label, "authenticity": "Genuine", "confidence": "Medium"},
    )


class TestRepaintCorrectness:
    """Guards on the root cause of the badge-smearing bug."""

    def test_bounding_rect_excludes_badge_space(self, canvas: Any) -> None:
        """A badge must never be accounted for in the item's bounding rect.

        If it were, the item would be painting device-space pixels outside the
        scene-space region Qt invalidates -- which is exactly what produced
        trails of stale text while dragging.
        """
        annotation = _annotation(100, 100, 300, 300, "ObjectTypeA")
        canvas.set_annotations([annotation], ["label", "authenticity", "confidence"])
        item = canvas.annotation_scene.item_for(annotation.id)

        from app.constants import BBOX_HANDLE_SIZE

        expected_pad = BBOX_HANDLE_SIZE * 2 + 4
        rect = item.boundingRect()
        box = item.rect

        assert rect.left() == pytest.approx(box.left() - expected_pad)
        assert rect.top() == pytest.approx(box.top() - expected_pad)
        assert rect.right() == pytest.approx(box.right() + expected_pad)
        assert rect.bottom() == pytest.approx(box.bottom() + expected_pad)

    def test_bounding_rect_is_unaffected_by_badge_content(self, canvas: Any) -> None:
        short = _annotation(100, 100, 300, 300, "A")
        canvas.set_annotations([short], ["label"])
        item = canvas.annotation_scene.item_for(short.id)
        narrow = item.boundingRect()

        item.sync_from(short, ["A very long label indeed that would need a wide chip"])
        assert item.boundingRect() == narrow

    def test_view_repaints_the_whole_viewport(self, canvas: Any) -> None:
        """Device-space overlays require full-viewport updates to stay clean."""
        from PyQt6.QtWidgets import QGraphicsView

        assert (
            canvas.viewportUpdateMode()
            is QGraphicsView.ViewportUpdateMode.FullViewportUpdate
        )

    def test_item_paint_does_not_reset_the_transform(self, canvas: Any) -> None:
        """Resetting the transform inside an item is what escaped the clip."""
        import inspect

        from app.ui.widgets.canvas import BBoxItem

        source = inspect.getsource(BBoxItem.paint)
        assert "resetTransform" not in source


class TestBadgePlacement:
    def test_badges_do_not_overlap_each_other(self, canvas: Any) -> None:
        """Two boxes at nearly the same spot must not stack their labels."""
        from PyQt6.QtCore import QRectF

        annotations = [
            _annotation(200, 200, 400, 400, "ObjectTypeA"),
            _annotation(210, 205, 410, 405, "ObjectTypeB"),
            _annotation(220, 210, 420, 410, "ObjectTypeC"),
        ]
        canvas.set_annotations(annotations, ["label", "authenticity", "confidence"])

        placed: list[QRectF] = []
        viewport = QRectF(canvas.viewport().rect())
        preferred = QRectF(100, 100, 160, 20)
        for _ in range(3):
            chip = canvas._place_badge(
                preferred,
                anchor_y=100.0,
                height=20.0,
                viewport=viewport,
                reserved=0.0,
                placed=placed,
            )
            assert chip is not None
            for taken in placed:
                assert not QRectF(chip).adjusted(-2, -2, 2, 2).intersects(taken)
            placed.append(QRectF(chip).adjusted(-2, -2, 2, 2))

    def test_badge_stays_inside_the_viewport(self, canvas: Any) -> None:
        from PyQt6.QtCore import QRectF

        viewport = QRectF(canvas.viewport().rect())
        # A box hard against the bottom-right corner.
        chip = canvas._place_badge(
            QRectF(viewport.right() + 500, viewport.bottom() + 500, 200, 20),
            anchor_y=viewport.bottom() + 500,
            height=20.0,
            viewport=viewport,
            reserved=0.0,
            placed=[],
        )
        assert chip is not None
        assert viewport.contains(chip), f"{chip} escaped {viewport}"

    def test_ai_marker_width_is_reserved(self, canvas: Any) -> None:
        """The AI chip sits to the right, so it must be inside the clamp too."""
        from PyQt6.QtCore import QRectF

        viewport = QRectF(canvas.viewport().rect())
        chip = canvas._place_badge(
            QRectF(viewport.right(), 100, 200, 20),
            anchor_y=100.0,
            height=20.0,
            viewport=viewport,
            reserved=26.0,
            placed=[],
        )
        assert chip is not None
        assert chip.right() + 26.0 <= viewport.right()


class TestRendering:
    def test_canvas_renders_with_badges(self, canvas: Any) -> None:
        from PyQt6.QtCore import QSize
        from PyQt6.QtGui import QColor, QPainter, QPixmap

        annotations = [
            _annotation(100, 100, 400, 400, "ObjectTypeA"),
            _annotation(600, 300, 900, 700, "ObjectTypeB"),
        ]
        canvas.set_annotations(annotations, ["label", "authenticity", "confidence"])
        canvas.show()

        target = QPixmap(QSize(900, 700))
        target.fill(QColor("#000000"))
        painter = QPainter(target)
        try:
            canvas.render(painter)
        finally:
            painter.end()
        assert not target.isNull()

    def test_moving_a_box_leaves_no_stale_badge(self, canvas: Any) -> None:
        """The regression itself: render, move, re-render, compare.

        The old label position must come back to the background colour once the
        box has moved away from it.
        """
        from PyQt6.QtCore import QSize
        from PyQt6.QtGui import QColor, QPainter, QPixmap

        annotation = _annotation(100, 600, 400, 900, "UNMISTAKABLE")
        canvas.set_annotations([annotation], ["label"])
        canvas.show()

        def render() -> Any:
            target = QPixmap(QSize(900, 700))
            target.fill(QColor("#000000"))
            painter = QPainter(target)
            try:
                canvas.render(painter)
            finally:
                painter.end()
            return target.toImage()

        before = render()
        item = canvas.annotation_scene.item_for(annotation.id)
        old_anchor = canvas.mapFromScene(item.rect.topLeft())

        # Move the box far away, exactly as a drag would.
        item.sync_from(
            Annotation(
                id=annotation.id,
                bbox=BBox(x1=1000, y1=100, x2=1300, y2=400),
                fields=annotation.fields,
            ),
            ["UNMISTAKABLE"],
        )
        after = render()

        # Sample where the badge used to be. Anything non-background there
        # would be a stale chip.
        sample_y = max(0, min(before.height() - 1, old_anchor.y() - 10))
        differing = 0
        for x in range(max(0, old_anchor.x()), min(before.width(), old_anchor.x() + 90), 3):
            if before.pixelColor(x, sample_y) != after.pixelColor(x, sample_y):
                differing += 1
        # The region must have *changed* (the badge was there, now it is not).
        assert differing > 0, "the badge never rendered at the original position"
