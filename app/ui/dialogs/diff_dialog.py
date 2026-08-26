"""Human review gate for model output.

Spec sections 31, 32, 69.

Nothing a model produces may become ground truth without a person looking at it
first. This dialog is that gate: it pairs every suggested object with the
existing annotation it most likely refers to, shows a field-by-field
``CURRENT`` vs ``AI SUGGESTION`` table, and writes **only** the rows the user
ticked -- as a single undo step.

Two defaults encode the safety policy:

* a value that does not exist yet (``added``) starts ticked, because accepting
  it destroys nothing;
* a value that would overwrite an annotation a human has already reviewed
  starts *unticked* and is called out in a warning strip, because that is the
  most expensive mistake the application can make.

:class:`ModeBanner` lives here rather than in ``app/ui/widgets`` (owned
elsewhere) because the AI panel and this dialog must state the analysis mode in
exactly the same words: if the model never saw the image, both surfaces have to
say so identically.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.constants import BBOX_KEY, AnalysisMode, Severity
from app.models.annotation import Annotation, BBox
from app.models.dataset import ImageRecord
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens, mix
from app.ui.widgets.common import (
    Badge,
    Card,
    ElidedLabel,
    SectionHeader,
    set_property,
)
from app.ui.widgets.json_editor import JsonEditorWidget
from app.utils.json_utils import diff_records, dumps
from app.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "SuggestionDiffDialog",
    "ModeBanner",
    "DiffRow",
    "ObjectDiff",
    "pair_suggestions",
    "build_rows",
    "SuggestionSummary",
    "summarise_suggestion",
    "wrap_for_tooltip",
]

#: Boxes overlapping by at least this much are considered the same object.
DEFAULT_IOU_THRESHOLD = 0.5

#: Hard cap on the text kept per cell. Qt elides the visible part and the
#: tooltip shows a wrapped copy; the Raw Response tab always holds the whole
#: answer, so nothing the model said is ever unreachable.
_MAX_CELL_CHARS = 4000

_COL_CHECK = 0
_COL_FIELD = 1
_COL_CURRENT = 2
_COL_SUGGESTED = 3


# ---------------------------------------------------------------------------
# Mode banner (shared with the AI panel)
# ---------------------------------------------------------------------------


class ModeBanner(QFrame):
    """States, unmissably, whether the model actually saw the image.

    Painted rather than styled: the global sheet has no "large warning slab"
    rule, and this message must never quietly degrade into ordinary body text
    after a theme change. All colours come from :class:`DesignTokens`.
    """

    _PAD = 12
    _ICON = 20
    _GAP = 10

    def __init__(
        self,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        compact: bool = False,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._compact = compact
        self._mode: AnalysisMode | None = None
        self._detail = ""
        self._title = "NO MODEL CONNECTED"
        self._body = "Choose a model server and test the connection to begin."
        self._tone = "neutral"

        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMinimumHeight(56)

    # -- state --------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self.updateGeometry()
        self.update()

    def set_mode(
        self,
        mode: AnalysisMode | None,
        *,
        detail: str = "",
        connected: bool = True,
    ) -> None:
        """Set the banner text from the mode a request would actually use."""
        self._mode = mode
        self._detail = detail.strip()

        if not connected or mode is None:
            self._tone = "neutral"
            self._title = "NO MODEL CONNECTED"
            self._body = (
                self._detail
                or "Choose a model server and test the connection before running "
                "an analysis."
            )
        elif mode is AnalysisMode.IMAGE_AND_TEXT:
            self._tone = "ai"
            self._title = AnalysisMode.IMAGE_AND_TEXT.label
            self._body = (
                "The image pixels are sent with the existing annotation JSON, so "
                "suggestions can describe what is actually visible."
            )
        else:
            self._tone = "warning"
            self._title = AnalysisMode.TEXT_ONLY.label
            self._body = (
                "This model has NOT seen the image. It is reasoning only about the "
                "metadata that already exists, so it cannot confirm, correct or "
                "discover anything visual. Treat every suggestion as a guess about "
                "text you already have."
            )
        if self._detail and connected:
            self._body = f"{self._body}  ({self._detail})"

        self.setToolTip(f"{self._title}\n\n{self._body}")
        self.updateGeometry()
        self.setMinimumHeight(self.heightForWidth(max(self.width(), 200)))
        self.update()

    @property
    def mode(self) -> AnalysisMode | None:
        return self._mode

    # -- geometry -----------------------------------------------------------

    def _colors(self) -> tuple[str, str]:
        t = self._tokens
        if self._tone == "ai":
            return t.ai_bg, t.ai
        if self._tone == "warning":
            return t.warning_bg, t.warning
        return t.bg_elevated, t.text_muted

    def _title_font(self) -> QFont:
        font = QFont(self.font())
        font.setBold(True)
        font.setPointSize(
            self._tokens.font_size_md if self._compact else self._tokens.font_size_lg
        )
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        return font

    def _body_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSize(self._tokens.font_size_sm)
        return font

    def _text_left(self) -> int:
        return self._PAD + self._ICON + self._GAP

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        text_width = max(60, width - self._text_left() - self._PAD)
        try:
            title_height = QFontMetrics(self._title_font()).height()
            body_rect = QFontMetrics(self._body_font()).boundingRect(
                QRect(0, 0, text_width, 4000),
                int(Qt.TextFlag.TextWordWrap),
                self._body,
            )
            body_height = body_rect.height()
        except Exception:  # noqa: BLE001 - never let a metrics quirk break layout
            title_height, body_height = 20, 36
        return self._PAD * 2 + title_height + 4 + body_height

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        width = max(self.width(), 320)
        return QSize(width, self.heightForWidth(width))

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        wanted = self.heightForWidth(self.width())
        if wanted != self.minimumHeight():
            self.setMinimumHeight(wanted)

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        del event
        t = self._tokens
        background, accent = self._colors()

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = self.rect().adjusted(0, 0, -1, -1)
            path = QPainterPath()
            path.addRoundedRect(
                float(rect.x()),
                float(rect.y()),
                float(rect.width()),
                float(rect.height()),
                float(t.radius_lg),
                float(t.radius_lg),
            )
            painter.fillPath(path, QBrush(QColor(background)))
            painter.setPen(QPen(QColor(accent), 1))
            painter.drawPath(path)

            # Left accent bar, clipped to the rounded silhouette.
            painter.save()
            painter.setClipPath(path)
            painter.fillRect(
                QRect(rect.x(), rect.y(), 4, rect.height()), QBrush(QColor(accent))
            )
            painter.restore()

            glyph = "ai" if self._tone == "ai" else "warning"
            if self._tone == "neutral":
                glyph = "info"
            pixmap = icon(glyph, color=accent, size=self._ICON).pixmap(
                self._ICON, self._ICON
            )
            painter.drawPixmap(self._PAD, self._PAD, pixmap)

            text_left = self._text_left()
            text_width = max(60, rect.width() - text_left - self._PAD)

            painter.setPen(QColor(accent))
            painter.setFont(self._title_font())
            title_height = painter.fontMetrics().height()
            painter.drawText(
                QRect(text_left, self._PAD, text_width, title_height),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                self._title,
            )

            painter.setFont(self._body_font())
            painter.setPen(QColor(mix(t.text_secondary, t.text_primary, 0.3)))
            painter.drawText(
                QRect(
                    text_left,
                    self._PAD + title_height + 4,
                    text_width,
                    rect.height() - self._PAD * 2 - title_height - 4,
                ),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                | int(Qt.TextFlag.TextWordWrap),
                self._body,
            )
        finally:
            painter.end()


# ---------------------------------------------------------------------------
# Diff model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DiffRow:
    """One ``[x] field  current  suggestion`` line of the review table."""

    path: str
    label: str
    current_text: str
    suggested_text: str
    status: str  # "added" | "changed"
    value: Any
    is_bbox: bool = False

    #: True when accepting this row overwrites a value a human already signed
    #: off on. Such rows start unticked and are counted in the warning strip.
    protected: bool = False
    checked: bool = True

    @property
    def tooltip(self) -> str:
        current = wrap_for_tooltip(self.current_text)
        suggested = wrap_for_tooltip(self.suggested_text)
        return f"{self.label}\n\nCurrent:\n{current}\n\nAI suggestion:\n{suggested}"


@dataclass(frozen=True)
class SuggestionSummary:
    """What a parsed suggestion would actually do, without building any UI.

    Lets a caller decide whether opening the review dialog is worth the user's
    click: a model that simply agreed with the stored annotation has nothing
    for a human to accept or reject.
    """

    objects: int
    matched: int
    new_objects: int
    changed_rows: int

    @property
    def is_actionable(self) -> bool:
        """True when there is at least one thing a human could apply."""
        return self.new_objects > 0 or self.changed_rows > 0

    def describe(self) -> str:
        if self.is_actionable:
            parts = []
            if self.changed_rows:
                parts.append(
                    f"{self.changed_rows} change"
                    + ("" if self.changed_rows == 1 else "s")
                )
            if self.new_objects:
                parts.append(
                    f"{self.new_objects} new object"
                    + ("" if self.new_objects == 1 else "s")
                )
            return " and ".join(parts)
        if self.objects:
            return "no changes — the model agreed with what is stored"
        return "nothing to review"


def summarise_suggestion(
    current: Sequence[Annotation],
    suggested: Sequence[Annotation],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> SuggestionSummary:
    """Count what a suggestion would change.

    Uses the same pairing and row construction the dialog does, so the answer
    can never disagree with what the dialog would have shown.
    """
    pairs = pair_suggestions(current, suggested, iou_threshold=iou_threshold)
    matched = 0
    new_objects = 0
    changed_rows = 0
    for suggestion, existing, _iou in pairs:
        if existing is None:
            new_objects += 1
        else:
            matched += 1
            changed_rows += len(build_rows(suggestion, existing))
    return SuggestionSummary(
        objects=len(pairs),
        matched=matched,
        new_objects=new_objects,
        changed_rows=changed_rows,
    )


@dataclass(slots=True)
class ObjectDiff:
    """One suggested object, paired with the annotation it likely refers to."""

    index: int
    suggested: Annotation
    current: Annotation | None
    iou: float
    rows: list[DiffRow] = field(default_factory=list)

    @property
    def is_new(self) -> bool:
        return self.current is None

    @property
    def checked_rows(self) -> list[DiffRow]:
        return [row for row in self.rows if row.checked]


def pair_suggestions(
    current: Sequence[Annotation],
    suggested: Sequence[Annotation],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> list[tuple[Annotation, Annotation | None, float]]:
    """Match suggested objects to existing ones.

    Identity wins over geometry: a helper that rewrites one field returns the
    annotation's own id, and that must never be mistaken for a different box
    that happens to overlap. Everything else is greedy best-IoU, and anything
    left over is a genuinely new object -- treating an unmatched suggestion as
    an edit of the nearest annotation is exactly the silent overwrite this
    dialog exists to prevent.
    """
    taken: set[str] = set()
    pairs: list[tuple[Annotation, Annotation | None, float]] = []
    by_id = {annotation.id: annotation for annotation in current}

    matched: dict[int, tuple[Annotation, float]] = {}
    for position, suggestion in enumerate(suggested):
        existing = by_id.get(suggestion.id)
        if existing is not None and existing.id not in taken:
            taken.add(existing.id)
            iou = 1.0
            if suggestion.bbox is not None and existing.bbox is not None:
                iou = existing.bbox.iou(suggestion.bbox)
            matched[position] = (existing, iou)

    scored: list[tuple[float, int, str]] = []
    for position, suggestion in enumerate(suggested):
        if position in matched or suggestion.bbox is None:
            continue
        for existing in current:
            if existing.bbox is None:
                continue
            score = existing.bbox.iou(suggestion.bbox)
            if score >= iou_threshold:
                scored.append((score, position, existing.id))
    scored.sort(key=lambda item: (-item[0], item[1]))

    for score, position, existing_id in scored:
        if position in matched or existing_id in taken:
            continue
        existing = by_id.get(existing_id)
        if existing is None:
            continue
        matched[position] = (existing, score)
        taken.add(existing_id)

    for position, suggestion in enumerate(suggested):
        pair = matched.get(position)
        if pair is None:
            pairs.append((suggestion, None, 0.0))
        else:
            pairs.append((suggestion, pair[0], pair[1]))
    return pairs


def _is_protected(annotation: Annotation | None) -> bool:
    """True when a human has signed off on this annotation."""
    if annotation is None:
        return False
    return bool(annotation.provenance.reviewed) or annotation.review_state.is_settled


def _shorten(text: str) -> str:
    """Flatten a value onto one line so every table row is the same height."""
    flat = " ".join(str(text).split())
    if len(flat) <= _MAX_CELL_CHARS:
        return flat
    return flat[: _MAX_CELL_CHARS - 1] + "…"


def wrap_for_tooltip(text: str, width: int = 100) -> str:
    """Hard-wrap a long value; an unwrapped tooltip runs off the screen."""
    if len(text) <= width:
        return text
    return "\n".join(textwrap.wrap(text, width)[:40])


def build_rows(suggestion: Annotation, existing: Annotation | None) -> list[DiffRow]:
    """Compute the review rows for one paired object.

    The bounding box gets its own row (with the IoU) instead of being buried in
    the field list, because a box change is the one edit a user cannot judge
    from text alone.
    """
    protected = _is_protected(existing)

    current_record = (
        existing.to_record(include_metadata=False) if existing is not None else {}
    )
    suggested_record = suggestion.to_record(include_metadata=False)
    current_record.pop(BBOX_KEY, None)
    suggested_record.pop(BBOX_KEY, None)

    rows: list[DiffRow] = []

    suggested_box = suggestion.bbox
    current_box = existing.bbox if existing is not None else None
    if suggested_box is not None and (
        current_box is None or not _boxes_equal(current_box, suggested_box)
    ):
        iou = current_box.iou(suggested_box) if current_box is not None else 0.0
        status = "changed" if current_box is not None else "added"
        label = BBOX_KEY if current_box is None else f"{BBOX_KEY}  (IoU {iou:.2f})"
        rows.append(
            DiffRow(
                path=BBOX_KEY,
                label=label,
                current_text=str(current_box) if current_box is not None else "—",
                suggested_text=str(suggested_box),
                status=status,
                value=suggested_box,
                is_bbox=True,
                protected=protected and status == "changed",
                checked=not (protected and status == "changed"),
            )
        )

    for diff in diff_records(current_record, suggested_record):
        if diff.status not in ("added", "changed"):
            continue
        row_protected = protected and diff.status == "changed"
        rows.append(
            DiffRow(
                path=diff.path,
                label=diff.path,
                current_text=_shorten(diff.render_current()),
                suggested_text=_shorten(diff.render_suggested()),
                status=diff.status,
                value=diff.suggested,
                protected=row_protected,
                checked=not row_protected,
            )
        )
    return rows


def _boxes_equal(a: BBox, b: BBox, tolerance: float = 0.5) -> bool:
    return (
        abs(a.x1 - b.x1) <= tolerance
        and abs(a.y1 - b.y1) <= tolerance
        and abs(a.x2 - b.x2) <= tolerance
        and abs(a.y2 - b.y2) <= tolerance
    )


# ---------------------------------------------------------------------------
# One object's card
# ---------------------------------------------------------------------------


class _ObjectCard(Card):
    """Header plus review table for a single suggested object."""

    def __init__(
        self,
        tokens: DesignTokens,
        choices: Sequence[tuple[str, str]],
        on_retarget: Callable[[int, str], None],
        on_toggle: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, elevated=True, margins=(12, 10, 12, 12), spacing=8)
        self._tokens = tokens
        self._on_retarget = on_retarget
        self._on_toggle = on_toggle
        self._diff: ObjectDiff | None = None
        self._items: list[QTableWidgetItem] = []
        self._updating = False

        header = QHBoxLayout()
        header.setSpacing(8)
        self._title = ElidedLabel("Object", self)
        self._title.setProperty("role", "subheading")
        header.addWidget(self._title, 1)

        self._match_badge = Badge("", "neutral", self)
        header.addWidget(self._match_badge)
        header.addStretch(1)

        pair_label = QLabel("Apply to:", self)
        pair_label.setProperty("role", "muted")
        header.addWidget(pair_label)

        self._target = QComboBox(self)
        self._target.setMinimumWidth(140)
        self._target.setMaximumWidth(260)
        self._target.setToolTip(
            "Which existing object this suggestion is written onto.\n"
            "Change it if the automatic match is wrong."
        )
        for text, value in choices:
            self._target.addItem(text, value)
        self._target.currentIndexChanged.connect(self._on_target_changed)
        header.addWidget(self._target)
        self.add_layout(header)

        self._table = QTableWidget(0, 4, self)
        self._table.setHorizontalHeaderLabels(["", "FIELD", "CURRENT", "AI SUGGESTION"])
        self._table.setProperty("role", "diff")
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.setWordWrap(False)
        self._table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._table.verticalHeader().setDefaultSectionSize(tokens.row_height + 4)
        # An explicit minimum beats the size hint, which grows with the widest
        # column and would otherwise force the dialog wider than the screen.
        self._table.setMinimumWidth(260)
        header_view = self._table.horizontalHeader()
        header_view.setSectionResizeMode(_COL_CHECK, QHeaderView.ResizeMode.Fixed)
        header_view.setSectionResizeMode(_COL_FIELD, QHeaderView.ResizeMode.Interactive)
        header_view.setSectionResizeMode(_COL_CURRENT, QHeaderView.ResizeMode.Stretch)
        header_view.setSectionResizeMode(_COL_SUGGESTED, QHeaderView.ResizeMode.Stretch)
        header_view.setHighlightSections(False)
        self._table.setColumnWidth(_COL_CHECK, 34)
        self._table.setColumnWidth(_COL_FIELD, 170)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.cellClicked.connect(self._on_cell_clicked)
        self.add(self._table)

        self._empty = QLabel("No differences — the model agreed with what is stored.", self)
        self._empty.setProperty("role", "muted")
        self._empty.setVisible(False)
        self.add(self._empty)

    # -- content ------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        self._tokens = tokens
        self._table.verticalHeader().setDefaultSectionSize(tokens.row_height + 4)
        self._recolour()

    def set_diff(self, diff: ObjectDiff, *, label_field: str) -> None:
        """Render one object; safe to call again after a re-pairing."""
        self._diff = diff
        label = diff.suggested.display_label(label_field)
        self._title.setText(f"Suggested object #{diff.index + 1} · {label}")

        if diff.current is None:
            self._match_badge.set_badge("NEW OBJECT", "success")
        elif diff.iou >= 0.999:
            self._match_badge.set_badge("MATCHED", "info")
        else:
            self._match_badge.set_badge(f"MATCHED · IoU {diff.iou:.2f}", "info")

        self._updating = True
        try:
            target_id = diff.current.id if diff.current is not None else ""
            index = self._target.findData(target_id)
            self._target.setCurrentIndex(max(0, index))
        finally:
            self._updating = False

        self._populate(diff)

    def _populate(self, diff: ObjectDiff) -> None:
        self._updating = True
        try:
            self._items = []
            self._table.clearContents()
            self._table.setRowCount(len(diff.rows))
            for row_index, row in enumerate(diff.rows):
                check = QTableWidgetItem()
                check.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                )
                check.setCheckState(
                    Qt.CheckState.Checked if row.checked else Qt.CheckState.Unchecked
                )
                check.setData(Qt.ItemDataRole.UserRole, row_index)
                self._table.setItem(row_index, _COL_CHECK, check)
                self._items.append(check)

                field_item = QTableWidgetItem(row.label)
                if row.protected:
                    field_item.setIcon(icon("human", color=self._tokens.human, size=14))
                    field_item.setToolTip(
                        "A human reviewed this object. Ticking this row overwrites "
                        "a value a person already signed off on."
                    )
                else:
                    field_item.setToolTip(row.tooltip)
                self._table.setItem(row_index, _COL_FIELD, field_item)

                current_item = QTableWidgetItem(row.current_text)
                current_item.setToolTip(wrap_for_tooltip(row.current_text))
                self._table.setItem(row_index, _COL_CURRENT, current_item)

                suggested_item = QTableWidgetItem(row.suggested_text)
                suggested_item.setToolTip(wrap_for_tooltip(row.suggested_text))
                self._table.setItem(row_index, _COL_SUGGESTED, suggested_item)
        finally:
            self._updating = False

        self._recolour()
        self._resize_to_contents()
        self._empty.setVisible(not diff.rows)
        self._table.setVisible(bool(diff.rows))

    def _recolour(self) -> None:
        """Colour rows by status; the palette must survive a theme switch."""
        if self._diff is None:
            return
        t = self._tokens
        added = QBrush(QColor(t.success))
        changed = QBrush(QColor(t.warning))
        muted = QBrush(QColor(t.text_muted))
        primary = QBrush(QColor(t.text_primary))
        human = QBrush(QColor(t.human))
        for row_index, row in enumerate(self._diff.rows):
            field_item = self._table.item(row_index, _COL_FIELD)
            current_item = self._table.item(row_index, _COL_CURRENT)
            suggested_item = self._table.item(row_index, _COL_SUGGESTED)
            if field_item is not None:
                field_item.setForeground(human if row.protected else primary)
            if current_item is not None:
                current_item.setForeground(muted)
            if suggested_item is not None:
                suggested_item.setForeground(added if row.status == "added" else changed)

    def _resize_to_contents(self) -> None:
        """Size the table to its rows so the dialog scrolls once, not twice."""
        try:
            header_height = self._table.horizontalHeader().sizeHint().height()
            section = self._table.verticalHeader().defaultSectionSize()
            rows = self._table.rowCount()
            self._table.setFixedHeight(header_height + rows * section + 6)
        except Exception:  # noqa: BLE001 - a sizing quirk must not break review
            logger.debug("Could not size the diff table", exc_info=True)

    # -- interaction --------------------------------------------------------

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or self._diff is None or item.column() != _COL_CHECK:
            return
        row_index = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(row_index, int) or not (0 <= row_index < len(self._diff.rows)):
            return
        self._diff.rows[row_index].checked = item.checkState() == Qt.CheckState.Checked
        self._on_toggle()

    def _on_cell_clicked(self, row: int, column: int) -> None:
        """Clicking anywhere on a row toggles it: a 34px target is unkind."""
        if column == _COL_CHECK or self._diff is None:
            return
        item = self._table.item(row, _COL_CHECK)
        if item is None:
            return
        item.setCheckState(
            Qt.CheckState.Unchecked
            if item.checkState() == Qt.CheckState.Checked
            else Qt.CheckState.Checked
        )

    def _on_target_changed(self, _index: int) -> None:
        if self._updating or self._diff is None:
            return
        value = self._target.currentData()
        self._on_retarget(self._diff.index, str(value or ""))

    def set_all_checked(self, checked: bool) -> None:
        if self._diff is None:
            return
        self._updating = True
        try:
            for row_index, row in enumerate(self._diff.rows):
                row.checked = checked
                item = self._table.item(row_index, _COL_CHECK)
                if item is not None:
                    item.setCheckState(
                        Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                    )
        finally:
            self._updating = False
        self._on_toggle()

    def refresh_checks(self) -> None:
        """Push ``DiffRow.checked`` back into the widgets after a bulk change."""
        if self._diff is None:
            return
        self._updating = True
        try:
            for row_index, row in enumerate(self._diff.rows):
                item = self._table.item(row_index, _COL_CHECK)
                if item is not None:
                    item.setCheckState(
                        Qt.CheckState.Checked if row.checked else Qt.CheckState.Unchecked
                    )
        finally:
            self._updating = False


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class SuggestionDiffDialog(QDialog):
    """Review a model suggestion and apply only what the user ticks.

    Signals:
        applied: emitted with the list of applied field paths once the user
            accepts. The AI panel uses it to fill in the history entry's
            ``fields_changed`` column.
    """

    applied = pyqtSignal(list)  # list[str] of applied field paths

    def __init__(
        self,
        service: DatasetService,
        current: list[Annotation],
        suggestion: Any,
        tokens: DesignTokens,
        parent: QWidget | None = None,
        *,
        analysis_mode: AnalysisMode = AnalysisMode.TEXT_ONLY,
        model_name: str = "",
        image_id: str | None = None,
        image_name: str = "",
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._tokens = tokens
        self._analysis_mode = analysis_mode
        self._model_name = model_name or "unknown model"
        self._image_id = image_id
        self._suggestion = suggestion
        self._current = list(current)
        self._applied_paths: list[str] = []

        suggested: list[Annotation] = []
        raw_annotations = getattr(suggestion, "annotations", None)
        if isinstance(raw_annotations, list):
            suggested = [a for a in raw_annotations if isinstance(a, Annotation)]
        self._suggested = suggested
        self._warnings = [
            str(w) for w in (getattr(suggestion, "warnings", None) or []) if str(w)
        ]

        self._objects: list[ObjectDiff] = []
        self._cards: list[_ObjectCard] = []

        title = "Review AI Suggestion"
        if image_name:
            title = f"Review AI Suggestion — {image_name}"
        self.setWindowTitle(title)
        self.setMinimumSize(760, 520)
        self.resize(980, 680)
        self.setSizeGripEnabled(True)

        self._build_objects()
        self._build_ui()
        self._update_counts()

    # -- construction -------------------------------------------------------

    def _build_objects(self) -> None:
        pairs = pair_suggestions(self._current, self._suggested)
        self._objects = []
        for index, (suggestion, existing, iou) in enumerate(pairs):
            diff = ObjectDiff(
                index=index, suggested=suggestion, current=existing, iou=iou
            )
            diff.rows = build_rows(suggestion, existing)
            self._objects.append(diff)

    def _target_choices(self) -> list[tuple[str, str]]:
        label_field = self._service.schema.label_field
        choices: list[tuple[str, str]] = [("New object", "")]
        for position, annotation in enumerate(self._current, start=1):
            choices.append(
                (f"#{position} {annotation.display_label(label_field)}", annotation.id)
            )
        return choices

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        layout.addLayout(self._build_header())

        self._banner = ModeBanner(self._tokens, self, compact=True)
        self._banner.set_mode(self._analysis_mode, connected=True)
        layout.addWidget(self._banner)

        self._review_warning = QLabel(self)
        self._review_warning.setProperty("role", "warning")
        self._review_warning.setWordWrap(True)
        self._review_warning.setVisible(False)
        layout.addWidget(self._review_warning)

        self._parse_warning = QLabel(self)
        self._parse_warning.setProperty("role", "muted")
        self._parse_warning.setWordWrap(True)
        if self._warnings:
            self._parse_warning.setText(
                "Parser notes: " + " · ".join(self._warnings[:6])
            )
            self._parse_warning.setToolTip("\n".join(self._warnings))
        self._parse_warning.setVisible(bool(self._warnings))
        layout.addWidget(self._parse_warning)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_changes_tab(), "Changes")
        self._tabs.addTab(self._build_raw_tab(), "Raw Response")
        layout.addWidget(self._tabs, 1)

        layout.addLayout(self._build_buttons())

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)

        heading = QLabel("Model output — nothing is saved until you apply it", self)
        heading.setProperty("role", "heading")
        row.addWidget(heading)
        row.addStretch(1)

        self._mode_badge = Badge(
            self._analysis_mode.label,
            "ai" if self._analysis_mode is AnalysisMode.IMAGE_AND_TEXT else "warning",
            self,
        )
        row.addWidget(self._mode_badge)

        self._model_badge = Badge(self._model_name, "neutral", self)
        self._model_badge.setToolTip(f"Suggested by {self._model_name}")
        row.addWidget(self._model_badge)
        return row

    def _build_changes_tab(self) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 8, 0, 0)
        page_layout.setSpacing(8)

        summary_row = QHBoxLayout()
        summary_row.setSpacing(8)
        self._summary = QLabel("", page)
        self._summary.setProperty("role", "caption")
        summary_row.addWidget(self._summary)
        summary_row.addStretch(1)

        check_all = QPushButton("Select all", page)
        check_all.setProperty("variant", "ghost")
        check_all.setToolTip("Tick every row in every object.")
        check_all.clicked.connect(lambda: self._set_all_checked(True))
        summary_row.addWidget(check_all)

        clear_all = QPushButton("Select none", page)
        clear_all.setProperty("variant", "ghost")
        clear_all.setToolTip("Untick every row in every object.")
        clear_all.clicked.connect(lambda: self._set_all_checked(False))
        summary_row.addWidget(clear_all)
        page_layout.addLayout(summary_row)

        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        container = QWidget(scroll)
        self._cards_layout = QVBoxLayout(container)
        self._cards_layout.setContentsMargins(0, 0, 8, 0)
        self._cards_layout.setSpacing(12)

        choices = self._target_choices()
        label_field = self._service.schema.label_field
        if not self._objects:
            empty = QLabel(
                "The model returned no objects to review.\n"
                "Nothing was changed. Check the Raw Response tab to see what it "
                "actually said.",
                container,
            )
            empty.setProperty("role", "muted")
            empty.setWordWrap(True)
            self._cards_layout.addWidget(empty)
        for diff in self._objects:
            card = _ObjectCard(
                self._tokens, choices, self._retarget, self._update_counts, container
            )
            card.set_diff(diff, label_field=label_field)
            self._cards_layout.addWidget(card)
            self._cards.append(card)
        self._cards_layout.addStretch(1)

        scroll.setWidget(container)
        page_layout.addWidget(scroll, 1)
        return page

    def _build_raw_tab(self) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 8, 0, 0)
        page_layout.setSpacing(8)

        caption = QLabel(
            "Exactly what the model returned, before any parsing or repair.", page
        )
        caption.setProperty("role", "muted")
        page_layout.addWidget(caption)

        self._raw_editor = JsonEditorWidget(page, read_only=True)
        self._raw_editor.set_tokens(self._tokens)
        self._raw_editor.set_text(self._raw_text())
        page_layout.addWidget(self._raw_editor, 1)

        if self._warnings:
            page_layout.addWidget(SectionHeader("Parser warnings", page))
            warnings = QLabel("\n".join(f"• {w}" for w in self._warnings), page)
            warnings.setProperty("role", "warning")
            warnings.setWordWrap(True)
            page_layout.addWidget(warnings)
        return page

    def _raw_text(self) -> str:
        raw = getattr(self._suggestion, "raw", None)
        if raw is None:
            return "(the model returned nothing)"
        try:
            if isinstance(raw, (dict, list)):
                text = dumps(raw, indent=2)
            else:
                text = str(raw)
        except Exception as exc:  # noqa: BLE001 - display must not fail
            logger.warning("Could not render the raw response: %s", exc)
            text = str(raw)
        if len(text) > 200_000:
            text = text[:200_000] + "\n… (truncated)"
        return text

    def _build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)

        self._protected_hint = QLabel("", self)
        self._protected_hint.setProperty("role", "muted")
        row.addWidget(self._protected_hint)
        row.addStretch(1)

        self._reject_button = QPushButton("Reject", self)
        self._reject_button.setProperty("variant", "danger")
        self._reject_button.setToolTip(
            "Discard this suggestion entirely. Nothing is written to the dataset."
        )
        self._reject_button.clicked.connect(self.reject)
        row.addWidget(self._reject_button)

        self._apply_all_button = QPushButton("Apply All", self)
        self._apply_all_button.setToolTip(
            "Apply every suggested value, including rows that are currently "
            "unticked."
        )
        self._apply_all_button.clicked.connect(self._on_apply_all)
        row.addWidget(self._apply_all_button)

        self._apply_button = QPushButton("Apply Selected", self)
        self._apply_button.setProperty("variant", "primary")
        self._apply_button.setDefault(True)
        self._apply_button.setToolTip("Apply only the ticked rows.")
        self._apply_button.clicked.connect(self._on_apply_selected)
        row.addWidget(self._apply_button)
        return row

    # -- state --------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Adopt a new palette (live theme switch)."""
        self._tokens = tokens
        self._banner.set_tokens(tokens)
        self._raw_editor.set_tokens(tokens)
        for card in self._cards:
            card.set_tokens(tokens)

    @property
    def applied_paths(self) -> list[str]:
        """Field paths written by the last successful apply."""
        return list(self._applied_paths)

    @property
    def suggested_count(self) -> int:
        return len(self._objects)

    def _all_rows(self) -> Iterable[tuple[ObjectDiff, DiffRow]]:
        for diff in self._objects:
            for row in diff.rows:
                yield diff, row

    def _update_counts(self) -> None:
        total = sum(len(diff.rows) for diff in self._objects)
        checked = sum(len(diff.checked_rows) for diff in self._objects)
        new_objects = sum(1 for diff in self._objects if diff.is_new)
        matched = len(self._objects) - new_objects
        protected = sum(1 for _, row in self._all_rows() if row.protected)

        self._summary.setText(
            f"{len(self._objects)} suggested object(s) · {matched} matched · "
            f"{new_objects} new · {checked}/{total} change(s) selected"
        )
        self._apply_button.setEnabled(checked > 0)
        self._apply_button.setText(
            "Apply Selected" if checked == 0 else f"Apply Selected ({checked})"
        )
        self._apply_all_button.setEnabled(total > 0)

        if protected:
            self._review_warning.setText(
                f"⚠ {protected} suggested change(s) would overwrite values on "
                f"human-reviewed objects. Those rows are unticked on purpose — "
                f"tick them only if you mean to replace curated data."
            )
            self._review_warning.setVisible(True)
            self._protected_hint.setText(
                f"{protected} row(s) protected by human review"
            )
        else:
            self._review_warning.setVisible(False)
            self._protected_hint.setText("")

    def _set_all_checked(self, checked: bool) -> None:
        for card in self._cards:
            card.set_all_checked(checked)
        self._update_counts()

    def _retarget(self, index: int, annotation_id: str) -> None:
        """Re-pair one suggestion with a different (or no) existing object."""
        try:
            if not (0 <= index < len(self._objects)):
                return
            diff = self._objects[index]
            new_current: Annotation | None = None
            if annotation_id:
                new_current = next(
                    (a for a in self._current if a.id == annotation_id), None
                )
            # Two suggestions must never write to the same annotation.
            if new_current is not None:
                for other in self._objects:
                    if other.index != index and other.current is not None:
                        if other.current.id == new_current.id:
                            other.current = None
                            other.iou = 0.0
                            other.rows = build_rows(other.suggested, None)
                            self._cards[other.index].set_diff(
                                other, label_field=self._service.schema.label_field
                            )
            diff.current = new_current
            if new_current is not None and new_current.bbox and diff.suggested.bbox:
                diff.iou = new_current.bbox.iou(diff.suggested.bbox)
            else:
                diff.iou = 1.0 if new_current is not None else 0.0
            diff.rows = build_rows(diff.suggested, new_current)
            self._cards[index].set_diff(
                diff, label_field=self._service.schema.label_field
            )
            self._update_counts()
        except Exception as exc:  # noqa: BLE001 - a slot must never raise
            logger.exception("Could not re-pair a suggestion")
            self._service.emit_status(
                f"Could not re-pair that suggestion: {exc}", Severity.ERROR
            )

    # -- applying -----------------------------------------------------------

    def _on_apply_selected(self) -> None:
        self._apply(lambda row: row.checked)

    def _on_apply_all(self) -> None:
        self._apply(lambda row: True, all_rows=True)

    def _apply(self, predicate: Callable[[DiffRow], bool], *, all_rows: bool = False) -> None:
        """Write the chosen rows as one undo step."""
        try:
            if self._target_record() is None:
                # The whole image is gone. Bail out before ``beginMacro``, or
                # every write fails and an undo step that undoes nothing is
                # left on the stack.
                self._service.emit_status(
                    "That image is no longer in the dataset; nothing was "
                    "applied.",
                    Severity.WARNING,
                )
                return

            selected: list[tuple[ObjectDiff, list[DiffRow]]] = []
            vanished = 0
            for diff in self._objects:
                rows = [row for row in diff.rows if predicate(row)]
                if not rows:
                    continue
                # An object deleted while the dialog was open must not be
                # resurrected, and must not leave an empty undo step behind.
                if diff.current is not None and not self._target_exists(diff.current.id):
                    vanished += 1
                    continue
                selected.append((diff, rows))
            if not selected:
                self._service.emit_status(
                    "Those objects no longer exist; nothing was applied."
                    if vanished
                    else "Nothing selected to apply.",
                    Severity.WARNING if vanished else Severity.INFO,
                )
                return

            protected = [row for _, rows in selected for row in rows if row.protected]
            if protected and not self._confirm_overwrite(protected, all_rows=all_rows):
                return

            applied_paths: list[str] = []
            failures = 0
            objects_touched = 0
            stack = self._service.undo_stack
            stack.beginMacro(f"Apply AI suggestion ({self._model_name})")
            try:
                for diff, rows in selected:
                    ok, paths = self._apply_one(diff, rows)
                    if ok:
                        objects_touched += 1
                        applied_paths.extend(paths)
                    else:
                        failures += 1
            finally:
                stack.endMacro()

            self._applied_paths = sorted(set(applied_paths))
            if objects_touched == 0:
                self._service.emit_status(
                    "Nothing could be applied — the target objects no longer exist.",
                    Severity.ERROR,
                )
                return

            message = (
                f"Applied {len(applied_paths)} value(s) to {objects_touched} object(s) "
                f"from {self._model_name}."
            )
            if failures:
                message += f" {failures} object(s) could not be written."
            if vanished:
                message += (
                    f" {vanished} target object(s) had been deleted and were skipped."
                )
            self._service.emit_status(
                message, Severity.WARNING if (failures or vanished) else Severity.INFO
            )
            self.applied.emit(self._applied_paths)
            self.accept()
        except Exception as exc:  # noqa: BLE001 - a slot must never raise
            logger.exception("Applying an AI suggestion failed")
            self._service.emit_status(
                f"Could not apply the suggestion: {exc}", Severity.ERROR
            )
            QMessageBox.critical(
                self,
                "Could not apply",
                f"The suggestion could not be applied:\n\n{exc}\n\n"
                f"Nothing partial was left behind — undo once if anything changed.",
            )

    def _target_record(self) -> ImageRecord | None:
        """The image this review writes to, or ``None`` if it has been removed."""
        if self._image_id:
            return self._service.dataset.by_id(self._image_id)
        return self._service.current_image

    def _target_exists(self, annotation_id: str) -> bool:
        """True when the annotation this row targets is still in the dataset."""
        record = self._target_record()
        return record is not None and record.find_annotation(annotation_id) is not None

    def _apply_one(self, diff: ObjectDiff, rows: list[DiffRow]) -> tuple[bool, list[str]]:
        """Write one object's rows. Returns ``(succeeded, applied paths)``."""
        updates = {row.path: row.value for row in rows if not row.is_bbox}
        bbox_rows = [row for row in rows if row.is_bbox]
        # An unticked box row means "keep the current geometry" -- and for a new
        # object, "create it without one".
        new_bbox = diff.suggested.bbox if bbox_rows else None
        paths = [row.path for row in rows]

        if diff.current is not None:
            ok = self._service.apply_suggestion(
                diff.current.id,
                updates,
                image_id=self._image_id,
                bbox=new_bbox,
                apply_bbox=bool(bbox_rows),
                model_name=self._model_name,
            )
            return bool(ok), paths if ok else []

        created = self._service.create_annotation(
            new_bbox, image_id=self._image_id, fields={}, select=False
        )
        if created is None:
            return False, []
        # A second command stamps AI provenance onto the new object, so the
        # dataset never loses track of which values a model produced.
        self._service.apply_suggestion(
            created.id,
            updates,
            image_id=self._image_id,
            bbox=new_bbox,
            apply_bbox=new_bbox is not None,
            model_name=self._model_name,
        )
        return True, paths

    def _confirm_overwrite(self, protected: list[DiffRow], *, all_rows: bool) -> bool:
        """Say exactly what would be lost before replacing reviewed values."""
        names = ", ".join(sorted({row.path for row in protected})[:8])
        scope = "Apply All" if all_rows else "Apply Selected"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Overwrite human-reviewed values?")
        box.setText(
            f"{scope} will replace {len(protected)} value(s) that a human has "
            f"already reviewed."
        )
        box.setInformativeText(
            f"Fields affected: {names}\n\n"
            f"The previous values are recoverable with a single Undo, but the "
            f"review flag on those objects will be cleared."
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        yes = box.button(QMessageBox.StandardButton.Yes)
        if yes is not None:
            yes.setText("Overwrite")
            set_property(yes, "variant", "danger")
        return box.exec() == QMessageBox.StandardButton.Yes
