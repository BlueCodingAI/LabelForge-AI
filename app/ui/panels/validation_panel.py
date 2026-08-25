"""Validation results panel (spec section 24).

Designed to live in a bottom dock: a toolbar, a grouped result tree and a
one-line summary strip. The panel owns no validation logic -- it drives
:class:`~app.services.validation_service.ValidationService` asynchronously and
renders whatever report comes back, so a 50,000-image sweep never freezes the
window.

The panel is deliberately decoupled from navigation: activating an issue emits
:attr:`ValidationPanel.navigateRequested` and the main window decides how to
honour it. That keeps the panel usable from a dock, a dialog or a test.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.constants import APP_NAME, APP_VERSION, Severity
from app.services.dataset_service import DatasetService
from app.ui.icons import icon
from app.ui.theme import DesignTokens
from app.ui.widgets.common import (
    EmptyState,
    PanelHeader,
    ToolbarSeparator,
    set_property,
)
from app.utils.json_utils import write_json_atomic
from app.utils.logging import get_logger, log_exception

if TYPE_CHECKING:  # pragma: no cover - the service module is written in parallel
    from app.services.validation_service import (  # noqa: F401
        ValidationIssue,
        ValidationReport,
        ValidationService,
    )

__all__ = ["ValidationPanel"]

logger = get_logger(__name__)

#: ``(image_id, annotation_id | None)`` carried by every row.
ROLE_TARGET = int(Qt.ItemDataRole.UserRole) + 1
#: The issue object itself, kept for debugging and future context actions.
ROLE_ISSUE = int(Qt.ItemDataRole.UserRole) + 2

#: Icon glyph per severity.
_SEVERITY_ICON: dict[str, str] = {
    "error": "error",
    "warning": "warning",
    "info": "info",
}

#: Ordering rank; anything unrecognised sorts last rather than crashing.
_SEVERITY_RANK: dict[str, int] = {"error": 0, "warning": 1, "info": 2}

#: Expanding tens of thousands of rows costs more than the validation itself.
_AUTO_EXPAND_LIMIT = 300


# ---------------------------------------------------------------------------
# Duck-typed accessors
# ---------------------------------------------------------------------------
#
# ``ValidationIssue`` is owned by another module. Reading it through these
# helpers means a renamed or absent attribute degrades to a blank cell instead
# of taking the panel down mid-render.


def _severity_value(issue: Any) -> str:
    raw = getattr(issue, "severity", Severity.INFO)
    value = getattr(raw, "value", raw)
    return str(value).lower()


def _severity_rank(issue: Any) -> int:
    return _SEVERITY_RANK.get(_severity_value(issue), 3)


def _issue_location(issue: Any) -> str:
    """``ValidationIssue.location()`` is a method; tolerate a plain attribute."""
    location = getattr(issue, "location", None)
    if callable(location):
        try:
            return str(location() or "")
        except Exception:  # noqa: BLE001 - a bad __str__ must not kill the tree
            return ""
    return str(location or "")


def _issue_text(issue: Any, name: str) -> str:
    value = getattr(issue, name, None)
    return "" if value is None else str(value)


def _annotation_index(issue: Any) -> int:
    value = getattr(issue, "annotation_index", None)
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1


def _issue_row(issue: Any) -> dict[str, Any]:
    """Flat, JSON-safe view of one issue, shared by both export formats."""
    return {
        "severity": _severity_value(issue),
        "code": _issue_text(issue, "code"),
        "message": _issue_text(issue, "message"),
        "image_name": _issue_text(issue, "image_name"),
        "image_id": _issue_text(issue, "image_id"),
        "annotation_index": _annotation_index(issue),
        "annotation_id": _issue_text(issue, "annotation_id"),
        "field": _issue_text(issue, "field"),
        "location": _issue_location(issue),
    }


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or singular + "s")
    return f"{count:,} {word}"


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------


class _IssueTree(QTreeWidget):
    """Result tree that treats Return/Enter as "go to this issue".

    ``itemActivated`` is style-dependent on Windows, so the key is handled
    explicitly: keyboard navigation has to behave exactly like a double-click.
    """

    activateRequested = pyqtSignal(object)  # QTreeWidgetItem

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            current = self.currentItem()
            if current is not None:
                self.activateRequested.emit(current)
                event.accept()
                return
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


class ValidationPanel(QWidget):
    """Bottom-dock panel showing the result of the last validation run."""

    #: ``(image_id, annotation_id | None)`` -- the main window performs the jump.
    navigateRequested = pyqtSignal(str, object)

    #: ``(errors, warnings, infos)`` after every run, for a dock title badge.
    issueCountsChanged = pyqtSignal(int, int, int)

    def __init__(
        self,
        service: DatasetService,
        validation_service: Any,
        tokens: DesignTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ValidationPanel")
        self._service = service
        self._validation = validation_service
        self._tokens = tokens

        self._report: Any = None
        self._issues: list[Any] = []
        self._running = False
        self._cancelled = False
        self._stale = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._header = PanelHeader("Validation", self, icon_name="validate")
        self._expand_tool = self._header.add_tool(
            "chevron_down", "Expand every image", self.expand_all
        )
        self._collapse_tool = self._header.add_tool(
            "chevron_up", "Collapse every image", self.collapse_all
        )
        layout.addWidget(self._header)

        layout.addWidget(self._build_toolbar())
        layout.addWidget(self._build_progress_strip())

        self._tree = _IssueTree(self)
        self._tree.setColumnCount(3)
        self._tree.setHeaderLabels(["Issue", "Location", "Code"])
        self._tree.setUniformRowHeights(True)
        self._tree.setRootIsDecorated(True)
        self._tree.setAllColumnsShowFocus(True)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tree.setFrameShape(QTreeWidget.Shape.NoFrame)
        tree_header = self._tree.header()
        tree_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tree_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        tree_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        tree_header.setStretchLastSection(False)
        layout.addWidget(self._tree, 1)

        self._empty = EmptyState(
            "Nothing validated yet",
            self,
            icon_name="validate",
            action_text="Validate Now",
            hint=(
                "Check every image against the schema: missing required fields, "
                "out-of-range boxes, unknown keys and unreadable files."
            ),
        )
        self._empty.actionTriggered.connect(self.run_validation)
        layout.addWidget(self._empty, 1)

        layout.addWidget(self._build_summary_strip())

        self._wire()
        self._apply_running_state()
        self._render()

    # -- construction -------------------------------------------------------

    def _build_toolbar(self) -> QWidget:
        bar = QWidget(self)
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(8)

        self._run_button = QPushButton("Validate Now", bar)
        self._run_button.setProperty("variant", "primary")
        self._run_button.setIcon(icon("validate", size=14, color=self._tokens.accent_text))
        self._run_button.setToolTip("Re-check every image in the project")
        row.addWidget(self._run_button)

        self._check_files = QCheckBox("Check files on disk", bar)
        self._check_files.setChecked(True)
        self._check_files.setToolTip(
            "Also confirm every image file still exists and can be opened.\n"
            "Slower on large datasets, especially over a network share."
        )
        row.addWidget(self._check_files)

        row.addWidget(ToolbarSeparator(bar))

        self._severity_buttons: dict[str, QToolButton] = {}
        for severity, label in (
            ("error", "Errors"),
            ("warning", "Warnings"),
            ("info", "Info"),
        ):
            button = QToolButton(bar)
            button.setCheckable(True)
            button.setChecked(True)
            button.setText(f"{label} 0")
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setToolTip(f"Show or hide {label.lower()}")
            button.setProperty("severityLabel", label)
            self._severity_buttons[severity] = button
            row.addWidget(button)
        self._refresh_severity_icons()

        row.addWidget(ToolbarSeparator(bar))

        self._filter = QLineEdit(bar)
        self._filter.setObjectName("SearchField")
        self._filter.setPlaceholderText("Filter by message, code, image or field...")
        self._filter.setClearButtonEnabled(True)
        self._filter.addAction(
            icon("search", size=14, color=self._tokens.text_muted),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self._filter.setMinimumWidth(180)
        row.addWidget(self._filter, 1)

        self._export_button = QPushButton("Export Report", bar)
        self._export_button.setIcon(
            icon("export", size=14, color=self._tokens.text_secondary)
        )
        row.addWidget(self._export_button)

        return bar

    def _build_progress_strip(self) -> QWidget:
        strip = QWidget(self)
        row = QHBoxLayout(strip)
        row.setContentsMargins(8, 0, 8, 6)
        row.setSpacing(8)

        self._progress_label = QLabel("Validating...", strip)
        self._progress_label.setProperty("role", "muted")
        row.addWidget(self._progress_label)

        self._progress = QProgressBar(strip)
        self._progress.setRange(0, 0)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        row.addWidget(self._progress, 1)

        self._cancel_button = QPushButton("Cancel", strip)
        self._cancel_button.setProperty("variant", "ghost")
        self._cancel_button.setToolTip("Stop after the image currently being checked")
        row.addWidget(self._cancel_button)

        strip.setVisible(False)
        self._progress_strip = strip
        return strip

    def _build_summary_strip(self) -> QWidget:
        strip = QWidget(self)
        strip.setObjectName("ValidationSummary")
        row = QHBoxLayout(strip)
        row.setContentsMargins(12, 6, 12, 8)
        row.setSpacing(8)

        self._summary_icon = QLabel(strip)
        self._summary_icon.setFixedSize(16, 16)
        row.addWidget(self._summary_icon)

        self._summary = QLabel("", strip)
        self._summary.setProperty("role", "caption")
        row.addWidget(self._summary, 1)

        self._shown_count = QLabel("", strip)
        self._shown_count.setProperty("role", "muted")
        row.addWidget(self._shown_count)

        return strip

    def _wire(self) -> None:
        self._run_button.clicked.connect(self.run_validation)
        self._cancel_button.clicked.connect(self.cancel)
        self._export_button.clicked.connect(self.export_report)
        self._filter.textChanged.connect(self._on_filter_text_changed)
        for button in self._severity_buttons.values():
            button.toggled.connect(self._on_severity_toggled)

        self._tree.itemDoubleClicked.connect(self._on_item_activated)
        self._tree.activateRequested.connect(self._on_item_activated)

        self._service.projectChanged.connect(self._on_project_changed)
        self._service.datasetChanged.connect(self._mark_stale)
        self._service.annotationsChanged.connect(self._mark_stale)
        self._service.schemaChanged.connect(self._mark_stale)

        # The service is constructed in parallel; connect defensively so a
        # renamed signal costs one log line rather than the whole panel.
        for signal_name, slot in (
            ("progress", self._on_progress),
            ("finished", self._on_finished),
            ("failed", self._on_failed),
        ):
            signal = getattr(self._validation, signal_name, None)
            if signal is None:
                logger.warning("validation service has no %r signal", signal_name)
                continue
            try:
                signal.connect(slot)
            except Exception as exc:  # noqa: BLE001 - keep the panel usable
                log_exception(logger, f"Could not connect {signal_name}", exc)

    # -- theming ------------------------------------------------------------

    def set_tokens(self, tokens: DesignTokens) -> None:
        """Re-render every token-derived colour after a live theme switch."""
        self._tokens = tokens
        self._run_button.setIcon(icon("validate", size=14, color=tokens.accent_text))
        self._export_button.setIcon(icon("export", size=14, color=tokens.text_secondary))
        self._refresh_severity_icons()
        self._render()

    def _refresh_severity_icons(self) -> None:
        colors = {
            "error": self._tokens.danger,
            "warning": self._tokens.warning,
            "info": self._tokens.info,
        }
        for severity, button in self._severity_buttons.items():
            button.setIcon(
                icon(_SEVERITY_ICON[severity], size=13, color=colors[severity])
            )

    # -- state --------------------------------------------------------------

    @property
    def report(self) -> Any:
        """The last :class:`ValidationReport`, or ``None``."""
        return self._report

    @property
    def is_running(self) -> bool:
        return self._running

    def set_report(self, report: Any) -> None:
        """Adopt a report produced elsewhere (e.g. the export pre-flight check)."""
        self._report = report
        self._issues = list(getattr(report, "issues", ()) or ())
        self._stale = False
        self._cancelled = False
        self._update_severity_counts()
        self._render()
        self.issueCountsChanged.emit(*self._counts())

    def clear(self) -> None:
        """Drop the report -- used when the project is replaced."""
        self._report = None
        self._issues = []
        self._stale = False
        self._cancelled = False
        self._update_severity_counts()
        self._render()
        self.issueCountsChanged.emit(0, 0, 0)

    def expand_all(self) -> None:
        self._tree.expandAll()

    def collapse_all(self) -> None:
        self._tree.collapseAll()

    def focus_filter(self) -> None:
        self._filter.setFocus()
        self._filter.selectAll()

    # -- running ------------------------------------------------------------

    def run_validation(self) -> None:
        """Start an async validation sweep; a second call while busy is a no-op."""
        if self._running:
            return
        runner = getattr(self._validation, "run_async", None)
        if runner is None:
            self._show_error("Validation is unavailable in this build.")
            return
        if self._service.image_count == 0:
            self._service.emit_status(
                "Nothing to validate - the project has no images.", Severity.INFO
            )
            self.clear()
            return

        # The busy state goes up *before* the call: a service that finishes
        # synchronously would otherwise emit ``finished`` first and leave the
        # progress strip stuck on screen afterwards.
        self._cancelled = False
        self._running = True
        self._progress.setRange(0, 0)
        self._progress_label.setText("Validating...")
        self._apply_running_state()

        try:
            started = runner(
                self._service.project, check_files=self._check_files.isChecked()
            )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            self._running = False
            self._apply_running_state()
            log_exception(logger, "Could not start validation", exc)
            self._show_error(f"Could not start validation: {exc}")
            return
        if started is False:
            self._running = False
            self._apply_running_state()
            self._show_error("A validation run is already in progress.")

    def cancel(self) -> None:
        """Ask the service to stop; the partial report still arrives."""
        if not self._running:
            return
        self._cancelled = True
        self._progress_label.setText("Cancelling...")
        canceller = getattr(self._validation, "cancel", None)
        if canceller is None:
            return
        try:
            canceller()
        except Exception as exc:  # noqa: BLE001
            log_exception(logger, "Could not cancel validation", exc)

    def _apply_running_state(self) -> None:
        self._progress_strip.setVisible(self._running)
        self._run_button.setEnabled(not self._running)
        self._check_files.setEnabled(not self._running)
        self._cancel_button.setEnabled(self._running)

    # -- service slots ------------------------------------------------------

    def _on_progress(self, done: int, total: int) -> None:
        try:
            if total > 0:
                self._progress.setRange(0, int(total))
                self._progress.setValue(min(int(done), int(total)))
                self._progress_label.setText(f"Validating... {done:,} / {total:,}")
            else:
                self._progress.setRange(0, 0)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Validation progress update failed", exc)

    def _on_finished(self, report: Any) -> None:
        self._running = False
        self._apply_running_state()
        try:
            self._report = report
            self._issues = list(getattr(report, "issues", ()) or ())
            self._stale = False
            self._update_severity_counts()
            self._render()
            errors, warnings, infos = self._counts()
            self.issueCountsChanged.emit(errors, warnings, infos)
            if self._cancelled:
                self._service.emit_status(
                    "Validation cancelled - showing partial results.", Severity.WARNING
                )
            elif errors:
                self._service.emit_status(
                    f"Validation finished: {_plural(errors, 'error')}, "
                    f"{_plural(warnings, 'warning')}.",
                    Severity.ERROR,
                )
            else:
                self._service.emit_status(
                    f"Validation finished: no errors, {_plural(warnings, 'warning')}.",
                    Severity.INFO,
                )
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not render the validation report", exc)
            self._show_error(f"Could not render the validation report: {exc}")

    def _on_failed(self, message: str) -> None:
        self._running = False
        self._apply_running_state()
        self._show_error(str(message))

    def _on_project_changed(self, _project: Any) -> None:
        self.clear()

    def _on_filter_text_changed(self, _text: str) -> None:
        self._render()

    def _on_severity_toggled(self, _checked: bool) -> None:
        self._render()

    def _mark_stale(self, *_args: Any) -> None:
        """The dataset changed under a finished report; say so rather than lie."""
        if self._report is not None and not self._stale:
            self._stale = True
            self._update_summary(self._visible_issue_count())

    def _show_error(self, message: str) -> None:
        self._service.emit_status(message, Severity.ERROR)
        set_property(self._summary, "role", "error")
        self._summary.setText(message)
        self._summary.setToolTip(message)
        self._summary_icon.setPixmap(
            icon("error", size=14, color=self._tokens.danger).pixmap(14, 14)
        )

    # -- filtering ----------------------------------------------------------

    def _counts(self) -> tuple[int, int, int]:
        errors = warnings = infos = 0
        for issue in self._issues:
            severity = _severity_value(issue)
            if severity == "error":
                errors += 1
            elif severity == "warning":
                warnings += 1
            else:
                infos += 1
        return errors, warnings, infos

    def _update_severity_counts(self) -> None:
        errors, warnings, infos = self._counts()
        for severity, count in (
            ("error", errors),
            ("warning", warnings),
            ("info", infos),
        ):
            button = self._severity_buttons[severity]
            label = button.property("severityLabel") or severity.title()
            button.setText(f"{label} {count:,}")

    def _active_severities(self) -> set[str]:
        return {
            severity
            for severity, button in self._severity_buttons.items()
            if button.isChecked()
        }

    def _filtered_issues(self) -> list[Any]:
        allowed = self._active_severities()
        needle = self._filter.text().strip().lower()
        result: list[Any] = []
        for issue in self._issues:
            severity = _severity_value(issue)
            # An unrecognised severity is never hidden: better a stray row than
            # a silently swallowed problem.
            if severity in _SEVERITY_RANK and severity not in allowed:
                continue
            if needle and not self._matches(issue, needle):
                continue
            result.append(issue)
        return result

    @staticmethod
    def _matches(issue: Any, needle: str) -> bool:
        haystack = " ".join(
            (
                _issue_text(issue, "message"),
                _issue_text(issue, "code"),
                _issue_text(issue, "image_name"),
                _issue_text(issue, "field"),
                _issue_location(issue),
            )
        ).lower()
        return needle in haystack

    def _visible_issue_count(self) -> int:
        return len(self._filtered_issues())

    # -- rendering ----------------------------------------------------------

    def _render(self) -> None:
        """Rebuild the tree from the current report plus filter state."""
        issues = self._filtered_issues()
        self._tree.setUpdatesEnabled(False)
        try:
            self._tree.clear()
            for image_id, image_name, group in self._group(issues):
                parent = self._make_group_item(image_id, image_name, group)
                for issue in group:
                    parent.addChild(self._make_issue_item(issue, image_id))
                self._tree.addTopLevelItem(parent)
            if len(issues) <= _AUTO_EXPAND_LIMIT:
                self._tree.expandAll()
        finally:
            self._tree.setUpdatesEnabled(True)

        has_rows = bool(issues)
        self._tree.setVisible(has_rows)
        self._empty.setVisible(not has_rows)
        if not has_rows:
            self._update_empty_state()

        self._export_button.setEnabled(has_rows)
        self._export_button.setToolTip(
            "Write the visible issues to JSON or CSV"
            if has_rows
            else "Nothing to export - no issues are visible."
        )
        self._expand_tool.setEnabled(has_rows)
        self._collapse_tool.setEnabled(has_rows)
        self._update_summary(len(issues))

    def _group(self, issues: Sequence[Any]) -> list[tuple[str, str, list[Any]]]:
        """Group by image, ordered by worst severity then image name.

        Grouping happens here rather than through ``report.by_image()`` so the
        active severity/text filter is honoured without a second pass.
        """
        buckets: dict[str, list[Any]] = {}
        names: dict[str, str] = {}
        # Built at most once per render, and only for reports that omit
        # ``image_name``: ``DatasetService.image_by_id`` rebuilds its index on
        # every call, so one lookup per group would be O(groups x images).
        file_names: dict[str, str] | None = None
        for issue in issues:
            image_id = _issue_text(issue, "image_id")
            buckets.setdefault(image_id, []).append(issue)
            if image_id not in names:
                name = _issue_text(issue, "image_name")
                if not name:
                    if file_names is None:
                        file_names = self._file_names()
                    name = file_names.get(image_id) or (image_id or "Project")
                names[image_id] = name

        ordered: list[tuple[str, str, list[Any]]] = []
        for image_id, group in buckets.items():
            group.sort(
                key=lambda i: (
                    _severity_rank(i),
                    _annotation_index(i),
                    _issue_text(i, "code"),
                )
            )
            ordered.append((image_id, names[image_id], group))
        ordered.sort(
            key=lambda entry: (_severity_rank(entry[2][0]), entry[1].lower(), entry[0])
        )
        return ordered

    def _file_names(self) -> dict[str, str]:
        """``image_id -> file name`` for reports that carry no ``image_name``."""
        try:
            return {
                record.id: record.file_name
                for record in self._service.dataset.images
            }
        except Exception as exc:  # noqa: BLE001 - a name is cosmetic
            log_exception(logger, "Could not read the image names", exc)
            return {}

    def _make_group_item(
        self, image_id: str, image_name: str, issues: Sequence[Any]
    ) -> QTreeWidgetItem:
        counts: dict[str, int] = {}
        for issue in issues:
            severity = _severity_value(issue)
            counts[severity] = counts.get(severity, 0) + 1
        parts = [
            _plural(counts[key], key)
            for key in ("error", "warning", "info")
            if counts.get(key)
        ]
        item = QTreeWidgetItem([image_name, " · ".join(parts), ""])
        item.setIcon(0, icon("image", size=14, color=self._tokens.text_secondary))
        item.setData(0, ROLE_TARGET, (image_id, None))
        item.setToolTip(0, f"{image_name}\nDouble-click to open this image")
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        return item

    def _make_issue_item(self, issue: Any, image_id: str) -> QTreeWidgetItem:
        severity = _severity_value(issue)
        message = _issue_text(issue, "message")
        item = QTreeWidgetItem(
            [message, _issue_location(issue), _issue_text(issue, "code")]
        )
        color = {
            "error": self._tokens.danger,
            "warning": self._tokens.warning,
            "info": self._tokens.info,
        }.get(severity, self._tokens.text_secondary)
        item.setIcon(0, icon(_SEVERITY_ICON.get(severity, "info"), size=13, color=color))

        annotation_id = _issue_text(issue, "annotation_id") or None
        item.setData(0, ROLE_TARGET, (image_id, annotation_id))
        item.setData(0, ROLE_ISSUE, issue)

        tooltip = [severity.upper(), message]
        field = _issue_text(issue, "field")
        if field:
            tooltip.append(f"field: {field}")
        location = _issue_location(issue)
        if location:
            tooltip.append(location)
        tooltip.append("Double-click or press Enter to go there")
        item.setToolTip(0, "\n".join(tooltip))
        return item

    def _update_empty_state(self) -> None:
        if self._report is None:
            self._empty.set_message(
                "Nothing validated yet",
                "Check every image against the schema: missing required fields, "
                "out-of-range boxes, unknown keys and unreadable files.",
            )
            return
        if not self._issues:
            checked = int(getattr(self._report, "checked_images", 0) or 0)
            self._empty.set_message(
                "No issues found",
                f"{_plural(checked, 'image')} checked and every one passed.",
            )
            return
        self._empty.set_message(
            "No issues match the current filter",
            "Clear the text filter or re-enable a severity above.",
        )

    def _update_summary(self, visible: int) -> None:
        errors, warnings, infos = self._counts()
        total = errors + warnings + infos

        if self._report is None:
            set_property(self._summary, "role", "muted")
            self._summary.setText("No validation run yet.")
            self._summary.setToolTip("")
            self._summary_icon.setPixmap(
                icon("info", size=14, color=self._tokens.text_muted).pixmap(14, 14)
            )
            self._shown_count.setText("")
            return

        checked = int(getattr(self._report, "checked_images", 0) or 0)
        duration = float(getattr(self._report, "duration_seconds", 0.0) or 0.0)

        if total == 0:
            role, glyph, color = "success", "success", self._tokens.success
            text = (
                f"No issues found — {_plural(checked, 'image')} "
                f"checked in {duration:.1f} s."
            )
        else:
            text = (
                f"{_plural(errors, 'error')} · {_plural(warnings, 'warning')} "
                f"· {infos:,} info across {_plural(checked, 'image')}, "
                f"checked in {duration:.1f} s"
            )
            if errors:
                role, glyph, color = "error", "error", self._tokens.danger
            elif warnings:
                role, glyph, color = "warning", "warning", self._tokens.warning
            else:
                role, glyph, color = "caption", "info", self._tokens.info

        if self._cancelled:
            text += "  (cancelled - partial results)"
        if self._stale:
            text += "  (the dataset changed since this run)"

        set_property(self._summary, "role", role)
        self._summary.setText(text)
        self._summary.setToolTip(text)
        self._summary_icon.setPixmap(icon(glyph, size=14, color=color).pixmap(14, 14))
        self._shown_count.setText(
            "" if visible == total else f"showing {visible:,} of {total:,}"
        )

    # -- interaction --------------------------------------------------------

    def _on_item_activated(self, item: Any, _column: int = 0) -> None:
        """Emit the navigation request; the main window performs the jump."""
        try:
            if not isinstance(item, QTreeWidgetItem):
                return
            target = item.data(0, ROLE_TARGET)
            if not target:
                return
            image_id, annotation_id = target
            if not image_id:
                return
            self.navigateRequested.emit(str(image_id), annotation_id)
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(logger, "Could not navigate to the selected issue", exc)
            self._show_error(f"Could not open that issue: {exc}")

    # -- export -------------------------------------------------------------

    def export_report(self) -> Path | None:
        """Write the visible issues to a user-chosen JSON or CSV file.

        Exporting the *visible* set (not the whole report) is deliberate: the
        filter state is what the user is looking at, and it is recorded in the
        JSON payload so the file is self-describing.
        """
        issues = self._filtered_issues()
        if not issues:
            self._service.emit_status(
                "There are no visible issues to export.", Severity.WARNING
            )
            return None

        path_text, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Validation Report",
            self._suggested_export_name(),
            "JSON report (*.json);;CSV report (*.csv)",
        )
        if not path_text:
            return None

        path = Path(path_text)
        if not path.suffix:
            path = path.with_suffix(
                ".csv" if "csv" in (selected_filter or "").lower() else ".json"
            )

        try:
            if path.suffix.lower() == ".csv":
                self._write_csv(path, issues)
            else:
                self._write_json(path, issues)
        except OSError as exc:
            log_exception(
                logger, "Could not write the validation report", exc, path=path
            )
            self._show_error(f"Could not write {path.name}: {exc}")
            QMessageBox.warning(
                self, "Export failed", f"{path} could not be written.\n\n{exc}"
            )
            return None
        except Exception as exc:  # noqa: BLE001 - never raise out of a slot
            log_exception(
                logger, "Could not build the validation report", exc, path=path
            )
            self._show_error(f"Could not build the report: {exc}")
            return None

        self._service.emit_status(
            f"Exported {len(issues):,} of {len(self._issues):,} issues to {path.name}.",
            Severity.INFO,
        )
        return path

    def _suggested_export_name(self) -> str:
        project = self._service.project
        stem = str(getattr(project, "display_name", "") or "validation")
        safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in stem).strip()
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        base = f"{safe or 'validation'}-validation-{stamp}.json"
        directory = getattr(project, "project_dir", None)
        return str(Path(directory) / base) if directory else base

    def _write_json(self, path: Path, issues: Sequence[Any]) -> None:
        errors, warnings, infos = self._counts()
        payload = {
            "generated_by": f"{APP_NAME} {APP_VERSION}",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "project": str(getattr(self._service.project, "display_name", "")),
            "checked_images": int(getattr(self._report, "checked_images", 0) or 0),
            "duration_seconds": round(
                float(getattr(self._report, "duration_seconds", 0.0) or 0.0), 3
            ),
            "totals": {"errors": errors, "warnings": warnings, "infos": infos},
            "filters": {
                "severities": sorted(self._active_severities()),
                "text": self._filter.text().strip(),
                "exported_issues": len(issues),
                "total_issues": len(self._issues),
            },
            "issues": [_issue_row(issue) for issue in issues],
        }
        write_json_atomic(path, payload)

    @staticmethod
    def _write_csv(path: Path, issues: Iterable[Any]) -> None:
        columns = [
            "severity",
            "code",
            "message",
            "image_name",
            "image_id",
            "annotation_index",
            "annotation_id",
            "field",
            "location",
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" is mandatory on Windows or every row gains a blank line;
        # utf-8-sig keeps Excel from mangling non-ASCII messages.
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for issue in issues:
                writer.writerow(_issue_row(issue))
