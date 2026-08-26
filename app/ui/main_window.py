"""The application's main window.

Assembles the three-panel workspace, the menu bar, the toolbar, the status bar
and the keyboard map, then wires every panel to the shared services. All
business logic lives in ``app/services``; this module is composition and
presentation only.

Dialogs are imported lazily inside their handlers so that startup does not pay
for windows the user may never open.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PyQt6.QtCore import QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDesktopServices,
    QKeySequence,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app.constants import (
    APP_NAME,
    APP_VERSION,
    PROJECT_FILE_EXTENSION,
    PROJECT_FILE_FILTER,
    BrowserFilter,
    CanvasTool,
    ReviewState,
    Severity,
    ThemeMode,
    WorkspaceMode,
)
from app.models.annotation import BBox
from app.models.dataset import ImageRecord
from app.models.project import Project
from app.services.autosave_service import AutosaveService
from app.services.dataset_service import DatasetService
from app.services.export_service import ExportService
from app.services.image_service import ImageService
from app.services.project_service import ProjectError, ProjectService
from app.settings import Settings
from app.ui.branding import app_icon
from app.ui.icons import icon, set_default_icon_color
from app.ui.panels.canvas_panel import CanvasPanel
from app.ui.panels.dataset_browser import DatasetBrowserPanel
from app.ui.panels.inspector import InspectorPanel
from app.ui.theme import ThemeManager
from app.ui.widgets.common import IconButton, Separator
from app.ui.widgets.toast import ToastManager
from app.utils.logging import get_logger, log_file_path

logger = get_logger(__name__)

__all__ = ["MainWindow"]


class MainWindow(QMainWindow):
    """The single top-level window."""

    themeChanged = pyqtSignal(object)

    def __init__(
        self,
        theme: ThemeManager,
        settings: Settings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._settings = settings

        # -- services ------------------------------------------------------
        self.dataset_service = DatasetService(self)
        self.project_service = ProjectService(settings, self)
        self.image_service = ImageService(self)
        self.export_service = ExportService(self)
        self.autosave_service = AutosaveService(
            self.dataset_service, self.project_service, parent=self
        )
        self._validation_service: Any = None
        self._statistics_service: Any = None
        self._import_service: Any = None
        self._model_service: Any = None
        self._validation_report: Any = None

        self._actions: dict[str, QAction] = {}
        self._mode = WorkspaceMode.ANNOTATE
        self._suppress_close_prompt = False

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.setMinimumSize(1100, 700)
        self.setAcceptDrops(True)
        self.setDockOptions(
            QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowTabbedDocks
        )

        self.toasts = ToastManager(self)
        self.toasts.set_enabled(settings.show_toasts)
        self.toasts.set_default_duration(settings.toast_duration_ms)

        self._build_actions()
        self._build_central()
        self._build_docks()
        self._build_menus()
        self._build_toolbar()
        self._build_status_bar()
        self._wire()
        self._apply_shortcuts()

        self._install_drop_zones()
        self._start_new_project()
        self._restore_layout()
        self._refresh_actions()

    # ==================================================================
    # Construction
    # ==================================================================

    def _build_central(self) -> None:
        """Three resizable panels, plus a separate Dataset-mode page."""
        self._stack = QStackedWidget(self)

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self._stack)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setHandleWidth(1)

        self.browser = DatasetBrowserPanel(
            self.dataset_service, self.image_service, self._theme.tokens, self._splitter
        )
        self.browser.setMinimumWidth(220)
        self._splitter.addWidget(self.browser)

        self.canvas_panel = CanvasPanel(
            self.dataset_service, self.image_service, self._theme.tokens, self._splitter
        )
        self.canvas_panel.setMinimumWidth(360)
        self._splitter.addWidget(self.canvas_panel)

        self.inspector = InspectorPanel(
            self.dataset_service, self._theme.tokens, self._splitter
        )
        self.inspector.setMinimumWidth(300)
        self._splitter.addWidget(self.inspector)

        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setStretchFactor(2, 0)
        self._splitter.setSizes([280, 900, 380])

        self._stack.addWidget(self._splitter)

        self._dataset_page = _DatasetModePage(self, self._theme.tokens)
        self._stack.addWidget(self._dataset_page)

        self.setCentralWidget(self._stack)

    def _build_docks(self) -> None:
        """AI and validation panels live in docks so they can be hidden."""
        self._ai_dock = QDockWidget("AI Assistant", self)
        self._ai_dock.setObjectName("AIDock")
        self._ai_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self._ai_dock.setWidget(_PlaceholderDock("AI panel unavailable", self))
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._ai_dock)
        self._ai_dock.hide()

        self._validation_dock = QDockWidget("Validation", self)
        self._validation_dock.setObjectName("ValidationDock")
        self._validation_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self._validation_dock.setWidget(_PlaceholderDock("Validation panel unavailable", self))
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._validation_dock)
        self._validation_dock.hide()

    # -- actions -------------------------------------------------------

    def _act(
        self,
        key: str,
        text: str,
        handler: Callable[[], Any],
        *,
        icon_name: str | None = None,
        tip: str = "",
        checkable: bool = False,
    ) -> QAction:
        action = QAction(text, self)
        if icon_name:
            action.setIcon(icon(icon_name, size=18))
        action.setStatusTip(tip or text)
        action.setToolTip(tip or text)
        action.setCheckable(checkable)
        action.triggered.connect(lambda *_: handler())
        self._actions[key] = action
        self.addAction(action)
        return action

    def _build_actions(self) -> None:
        a = self._act
        # File
        a("new_project", "&New Project", self.new_project, icon_name="new", tip="Start an empty project")
        a("open_project", "&Open Project…", self.open_project, icon_name="open")
        a("save", "&Save Project", self.save_project, icon_name="save")
        a("save_as", "Save Project &As…", self.save_project_as, icon_name="save_as")
        a("import", "&Import…", self.open_import_dialog, icon_name="import")
        a("export", "&Export…", self.open_export_dialog, icon_name="export")
        a("quit", "E&xit", self.close)

        # Edit
        self._undo_action = self.dataset_service.undo_stack.createUndoAction(self, "&Undo")
        self._undo_action.setIcon(icon("undo", size=18))
        self._redo_action = self.dataset_service.undo_stack.createRedoAction(self, "&Redo")
        self._redo_action.setIcon(icon("redo", size=18))
        self._actions["undo"] = self._undo_action
        self._actions["redo"] = self._redo_action
        self.addAction(self._undo_action)
        self.addAction(self._redo_action)

        a("copy", "&Copy Annotation", self.copy_selection, icon_name="copy")
        a("paste", "&Paste Annotation", self.paste_annotations, icon_name="paste")
        a("duplicate", "&Duplicate Annotation", self.duplicate_selection, icon_name="duplicate")
        a("delete_box", "De&lete Annotation", self.delete_selection, icon_name="delete")
        a("search", "&Find…", self.focus_search, icon_name="search")
        a("settings", "&Settings…", self.open_settings, icon_name="settings")

        # Dataset
        a("schema_manager", "&Schema Manager…", self.open_schema_manager, icon_name="schema")
        a("validate", "&Validate Dataset", self.run_validation, icon_name="validate")
        a("statistics", "Dataset &Statistics…", self.open_statistics, icon_name="stats")
        a("duplicates", "Find &Duplicates…", self.open_duplicates, icon_name="copy")
        a(
            "augmentation",
            "Image &Augmentation…",
            self.open_augmentation,
            icon_name="sliders",
            tip="Configure augmented copies generated during export",
        )
        a("clear_dataset", "&Remove All Images…", self.clear_dataset, icon_name="delete")

        # Annotation
        a("create_box", "&New Bounding Box", lambda: self.set_tool(CanvasTool.CREATE_BOX), icon_name="draw_box")
        a("select_tool", "&Select Tool", lambda: self.set_tool(CanvasTool.SELECT), icon_name="select")
        a("pan_tool", "&Pan Tool", lambda: self.set_tool(CanvasTool.PAN), icon_name="pan")
        a("approve", "&Approve", lambda: self.set_review_state(ReviewState.APPROVED), icon_name="approve")
        a("needs_review", "Needs &Review", lambda: self.set_review_state(ReviewState.UNREVIEWED), icon_name="review")
        a("reject", "Re&ject", lambda: self.set_review_state(ReviewState.REJECTED), icon_name="reject")

        # Model
        a("ai_analyze", "&Analyze Current Image", self.ai_analyze_image, icon_name="ai")
        a("ai_analyze_object", "Analyze Selected &Object", self.ai_analyze_object, icon_name="brain")
        a("ai_batch", "&Batch Analyze…", self.ai_batch, icon_name="play")
        a("model_manager", "&Model Servers…", self.open_model_manager, icon_name="server")
        a("prompt_manager", "&Prompt Templates…", self.open_prompt_manager, icon_name="code")
        a("test_connection", "&Test Connection", self.test_model_connection, icon_name="plug")

        # View
        a("fit_image", "&Fit Image", self.fit_image, icon_name="fit")
        a("zoom_100", "&Actual Size", lambda: self.canvas_panel.zoom_to_actual(), icon_name="zoom_100")
        a("zoom_in", "Zoom &In", lambda: self.canvas_panel.zoom_in(), icon_name="zoom_in")
        a("zoom_out", "Zoom &Out", lambda: self.canvas_panel.zoom_out(), icon_name="zoom_out")
        a("zoom_selection", "Zoom to &Selection", lambda: self.canvas_panel.zoom_to_selection(), icon_name="crop")
        a("toggle_theme", "Toggle &Theme", self.toggle_theme, icon_name="theme")
        a("next_image", "&Next Image", self.next_image, icon_name="next")
        a("prev_image", "&Previous Image", self.previous_image, icon_name="prev")
        a("next_image_alt", "Next Image (D)", self.next_image)
        a("prev_image_alt", "Previous Image (A)", self.previous_image)

        # Help
        a("about", "&About", self.open_about, icon_name="info")
        a("open_logs", "Open &Log Folder", self.open_log_folder, icon_name="folder")
        a("shortcuts", "&Keyboard Shortcuts", lambda: self.open_settings("Keyboard"), icon_name="keyboard")

    def _build_menus(self) -> None:
        bar = self.menuBar()
        get = self._actions.get

        file_menu = bar.addMenu("&File")
        for key in ("new_project", "open_project"):
            file_menu.addAction(self._actions[key])
        self._recent_menu = QMenu("Open &Recent", self)
        self._recent_menu.setIcon(icon("history", size=16))
        file_menu.addMenu(self._recent_menu)
        file_menu.addSeparator()
        for key in ("save", "save_as"):
            file_menu.addAction(self._actions[key])
        file_menu.addSeparator()
        for key in ("import", "export"):
            file_menu.addAction(self._actions[key])
        file_menu.addSeparator()
        file_menu.addAction(self._actions["quit"])

        edit_menu = bar.addMenu("&Edit")
        edit_menu.addAction(self._undo_action)
        edit_menu.addAction(self._redo_action)
        edit_menu.addSeparator()
        for key in ("copy", "paste", "duplicate", "delete_box"):
            edit_menu.addAction(self._actions[key])
        edit_menu.addSeparator()
        edit_menu.addAction(self._actions["search"])
        edit_menu.addAction(self._actions["settings"])

        dataset_menu = bar.addMenu("&Dataset")
        for key in ("schema_manager", "validate", "statistics", "duplicates"):
            dataset_menu.addAction(self._actions[key])
        dataset_menu.addAction(self._actions["augmentation"])
        dataset_menu.addSeparator()
        dataset_menu.addAction(self._actions["clear_dataset"])

        annotation_menu = bar.addMenu("&Annotation")
        for key in ("create_box", "select_tool", "pan_tool"):
            annotation_menu.addAction(self._actions[key])
        annotation_menu.addSeparator()
        for key in ("approve", "needs_review", "reject"):
            annotation_menu.addAction(self._actions[key])

        model_menu = bar.addMenu("&Model")
        for key in ("ai_analyze", "ai_analyze_object", "ai_batch"):
            model_menu.addAction(self._actions[key])
        model_menu.addSeparator()
        for key in ("model_manager", "prompt_manager", "test_connection"):
            model_menu.addAction(self._actions[key])

        view_menu = bar.addMenu("&View")
        for key in ("fit_image", "zoom_100", "zoom_in", "zoom_out", "zoom_selection"):
            view_menu.addAction(self._actions[key])
        view_menu.addSeparator()
        for key in ("prev_image", "next_image"):
            view_menu.addAction(self._actions[key])
        view_menu.addSeparator()

        mode_menu = view_menu.addMenu("&Workspace")
        self._mode_group = QActionGroup(self)
        self._mode_actions: dict[WorkspaceMode, QAction] = {}
        for mode in WorkspaceMode:
            action = QAction(mode.label, self)
            action.setCheckable(True)
            action.setChecked(mode is WorkspaceMode.ANNOTATE)
            action.triggered.connect(lambda _c=False, m=mode: self.set_workspace_mode(m))
            self._mode_group.addAction(action)
            self._mode_actions[mode] = action
            mode_menu.addAction(action)

        panels_menu = view_menu.addMenu("&Panels")
        panels_menu.addAction(self._ai_dock.toggleViewAction())
        panels_menu.addAction(self._validation_dock.toggleViewAction())
        view_menu.addSeparator()
        view_menu.addAction(self._actions["toggle_theme"])

        tools_menu = bar.addMenu("&Tools")
        tools_menu.addAction(self._actions["schema_manager"])
        tools_menu.addAction(self._actions["prompt_manager"])
        tools_menu.addAction(self._actions["duplicates"])
        tools_menu.addAction(self._actions["augmentation"])
        tools_menu.addSeparator()
        tools_menu.addAction(self._actions["open_logs"])

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self._actions["shortcuts"])
        help_menu.addAction(self._actions["open_logs"])
        help_menu.addSeparator()
        help_menu.addAction(self._actions["about"])

        self._rebuild_recent_menu()

    def _build_toolbar(self) -> None:
        bar = QToolBar("Main", self)
        bar.setObjectName("MainToolbar")
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        self._toolbar = bar

        # Menus keep the long names; the toolbar uses short ones so the strip
        # fits without spilling into Qt's overflow chevron.
        short_names = {
            "new_project": "New",
            "open_project": "Open",
            "save": "Save",
            "import": "Import",
            "export": "Export",
            "ai_analyze": "Analyze",
            "validate": "Validate",
        }
        for key, label in short_names.items():
            self._actions[key].setIconText(label)

        for key in ("new_project", "open_project", "save"):
            bar.addAction(self._actions[key])
        bar.addSeparator()
        for key in ("import", "export"):
            bar.addAction(self._actions[key])
        bar.addSeparator()

        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        for key in ("prev_image", "next_image"):
            bar.addAction(self._actions[key])
        bar.addSeparator()
        for key in ("select_tool", "create_box", "pan_tool"):
            action = self._actions[key]
            action.setCheckable(True)
            bar.addAction(action)
        self._tool_group = QActionGroup(self)
        for key in ("select_tool", "create_box", "pan_tool"):
            self._tool_group.addAction(self._actions[key])
        self._actions["select_tool"].setChecked(True)
        bar.addSeparator()
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        bar.addAction(self._actions["ai_analyze"])
        bar.addAction(self._actions["validate"])

        spacer = QWidget(bar)
        spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        bar.addWidget(spacer)

        # Workspace mode switch, right-aligned (spec 70).
        mode_host = QWidget(bar)
        mode_layout = QHBoxLayout(mode_host)
        mode_layout.setContentsMargins(0, 0, 6, 0)
        mode_layout.setSpacing(2)
        self._mode_buttons: dict[WorkspaceMode, IconButton] = {}
        for mode, icon_name, tip in (
            (WorkspaceMode.ANNOTATE, "edit", "Annotate: draw boxes and fill fields"),
            (WorkspaceMode.REVIEW, "review", "Review: verify imported and AI results"),
            (WorkspaceMode.DATASET, "stats", "Dataset: statistics, validation, schema"),
        ):
            button = IconButton(icon_name, tip, mode_host, size=17, checkable=True)
            button.setText(mode.label)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setMinimumWidth(84)
            button.clicked.connect(lambda _c=False, m=mode: self.set_workspace_mode(m))
            self._mode_buttons[mode] = button
            mode_layout.addWidget(button)
        self._mode_buttons[WorkspaceMode.ANNOTATE].setChecked(True)
        bar.addWidget(mode_host)

    def _build_status_bar(self) -> None:
        """The strip described in spec 64."""
        bar = self.statusBar()
        bar.setSizeGripEnabled(True)

        self._status_chips: dict[str, QLabel] = {}
        for key, initial, width in (
            ("position", "No images", 130),
            ("dimensions", "—", 100),
            ("zoom", "—", 78),
            ("objects", "Objects: 0", 92),
            ("dirty", "", 78),
            ("model", "AI: not configured", 150),
        ):
            label = QLabel(initial, bar)
            label.setObjectName("StatusChip")
            label.setMinimumWidth(width)
            bar.addPermanentWidget(label)
            self._status_chips[key] = label

    # ==================================================================
    # Wiring
    # ==================================================================

    def _wire(self) -> None:
        service = self.dataset_service

        service.currentImageChanged.connect(self._on_current_image_changed)
        service.annotationsChanged.connect(lambda _i: self._update_status())
        service.annotationUpdated.connect(lambda _i, _a: self._update_status())
        service.datasetChanged.connect(self._update_status)
        service.dirtyStateChanged.connect(self._on_dirty_changed)
        service.statusMessage.connect(self._on_status_message)
        service.projectChanged.connect(self._on_project_changed)
        service.selectionChanged.connect(lambda _a: self._refresh_actions())

        self.browser.importRequested.connect(self.open_import_dialog)
        self.browser.contextMenuRequested.connect(self._show_image_context_menu)

        self.canvas_panel.createBoxRequested.connect(self._on_create_box)
        self.canvas_panel.zoomChanged.connect(self._on_zoom_changed)
        self.canvas_panel.boxContextMenuRequested.connect(self._show_box_context_menu)
        self.canvas_panel.canvasContextMenuRequested.connect(self._show_canvas_context_menu)

        self.inspector.objectContextMenuRequested.connect(self._show_box_context_menu)
        self.inspector.aiActionRequested.connect(self._on_inspector_ai_action)
        self.inspector.manageSchemaRequested.connect(self.open_schema_manager)

        self.project_service.error.connect(lambda m: self.toasts.error(m))
        self.autosave_service.autosaved.connect(
            lambda p: self._status_chips["dirty"].setToolTip(f"Autosaved to {p}")
        )
        self.autosave_service.autosaveFailed.connect(lambda m: self.toasts.warning(m))
        self.export_service.failed.connect(lambda m: self.toasts.error(m))

        self._theme.themeChanged.connect(self._on_theme_changed)

        # Navigation is where a dirty image gets flushed to disk (spec 21).
        service.currentImageChanged.connect(lambda *_: self._flush_pending_edits())

    def _apply_shortcuts(self) -> None:
        """Bind every action to its configured key sequence."""
        for key, action in self._actions.items():
            sequence = self._settings.shortcut(key)
            if sequence:
                action.setShortcut(QKeySequence(sequence))
                action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self._undo_action.setShortcut(QKeySequence(self._settings.shortcut("undo")))
        self._redo_action.setShortcut(QKeySequence(self._settings.shortcut("redo")))
        # Tooltips carry the shortcut so the toolbar teaches the keyboard map.
        for action in self._actions.values():
            sequence = action.shortcut().toString()
            base = action.statusTip() or action.text().replace("&", "")
            action.setToolTip(f"{base}  ({sequence})" if sequence else base)

    # ==================================================================
    # Lazily-constructed services
    # ==================================================================

    def _get_validation_service(self) -> Any:
        if self._validation_service is None:
            try:
                from app.services.validation_service import ValidationService

                self._validation_service = ValidationService(self)
            except Exception as exc:  # noqa: BLE001
                logger.error("validation service unavailable: %s", exc)
                self.toasts.error(f"Validation is unavailable: {exc}")
        return self._validation_service

    def _get_statistics_service(self) -> Any:
        if self._statistics_service is None:
            try:
                from app.services.statistics_service import StatisticsService

                self._statistics_service = StatisticsService(self)
            except Exception as exc:  # noqa: BLE001
                logger.error("statistics service unavailable: %s", exc)
                self.toasts.error(f"Statistics are unavailable: {exc}")
        return self._statistics_service

    def _get_import_service(self) -> Any:
        if self._import_service is None:
            try:
                from app.services.import_service import ImportService

                self._import_service = ImportService(self)
            except Exception as exc:  # noqa: BLE001
                logger.error("import service unavailable: %s", exc)
                self.toasts.error(f"Import is unavailable: {exc}")
        return self._import_service

    def _get_model_service(self) -> Any:
        if self._model_service is None:
            try:
                from app.services.model_service import ModelService

                self._model_service = ModelService(self)
                self._model_service.capabilitiesChanged.connect(self._on_capabilities_changed)
                self._model_service.busyChanged.connect(self._on_model_busy)
                self._model_service.requestFinished.connect(self._on_analysis_finished)
                self._model_service.requestFailed.connect(
                    lambda _rid, message: self.toasts.error(f"Model request failed: {message}")
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("model service unavailable: %s", exc)
                self.toasts.error(f"Model integration is unavailable: {exc}")
        return self._model_service

    def _ensure_ai_panel(self) -> Any:
        widget = self._ai_dock.widget()
        if isinstance(widget, _PlaceholderDock):
            model_service = self._get_model_service()
            if model_service is None:
                return None
            try:
                from app.ui.panels.ai_panel import AIPanel

                panel = AIPanel(
                    self.dataset_service, model_service, self._theme.tokens, self._ai_dock
                )
                panel.suggestionReady.connect(self._on_suggestion_ready)
                panel.configureModelsRequested.connect(self.open_model_manager)
                panel.editPromptsRequested.connect(self.open_prompt_manager)
                self._ai_dock.setWidget(panel)
                widget = panel
            except Exception as exc:  # noqa: BLE001
                logger.error("AI panel unavailable: %s", exc, exc_info=exc)
                self.toasts.error(f"AI panel could not be loaded: {exc}")
                return None
        return widget

    def _ensure_validation_panel(self) -> Any:
        widget = self._validation_dock.widget()
        if isinstance(widget, _PlaceholderDock):
            validation_service = self._get_validation_service()
            if validation_service is None:
                return None
            try:
                from app.ui.panels.validation_panel import ValidationPanel

                panel = ValidationPanel(
                    self.dataset_service,
                    validation_service,
                    self._theme.tokens,
                    self._validation_dock,
                )
                panel.navigateRequested.connect(self._navigate_to_issue)
                if hasattr(validation_service, "finished"):
                    validation_service.finished.connect(self._on_validation_finished)
                self._validation_dock.setWidget(panel)
                widget = panel
            except Exception as exc:  # noqa: BLE001
                logger.error("validation panel unavailable: %s", exc, exc_info=exc)
                self.toasts.error(f"Validation panel could not be loaded: {exc}")
                return None
        return widget

    # ==================================================================
    # Project lifecycle
    # ==================================================================

    def _start_new_project(self) -> None:
        project = self.project_service.new_project()
        self.dataset_service.set_project(project)
        self.autosave_service.set_enabled(self._settings.autosave_enabled)
        self.autosave_service.set_interval(self._settings.autosave_interval_seconds)
        if self._settings.autosave_enabled:
            self.autosave_service.start()

    def new_project(self) -> bool:
        if not self._confirm_discard_changes("creating a new project"):
            return False
        self._start_new_project()
        self.toasts.info("New project created")
        return True

    def open_project(
        self, path: Path | str | None = None, *, report_errors: bool = True
    ) -> bool:
        """Open a project. Returns whether one was loaded.

        ``report_errors=False`` is used by the startup restore, where a stale
        recent entry should be skipped quietly instead of greeting the user
        with a modal about a file they never asked to open.
        """
        if path is None:
            start_dir = self._settings.last_project_dir or Path.home()
            selected, _ = QFileDialog.getOpenFileName(
                self, "Open Project", str(start_dir), PROJECT_FILE_FILTER
            )
            if not selected:
                return False
            path = Path(selected)
        path = Path(path)

        if not self._confirm_discard_changes("opening another project"):
            return False

        # Offer autosave recovery before loading the on-disk project.
        try:
            autosave = self.project_service.find_autosave(path)
        except Exception:  # noqa: BLE001
            autosave = None
        if autosave is not None and self._ask_recover_autosave(path, autosave):
            try:
                project = self.project_service.recover_autosave(path)
            except Exception as exc:  # noqa: BLE001
                self.toasts.error(f"Could not recover the autosave: {exc}")
                return False
            self.dataset_service.set_project(project)
            self.toasts.warning("Recovered unsaved changes from autosave")
            self._after_project_loaded(path)
            return True

        try:
            project = self.project_service.load(path)
        except ProjectError as exc:
            logger.warning("could not open %s: %s", path, exc)
            self._settings.remove_recent_project(path)
            self._rebuild_recent_menu()
            if report_errors:
                QMessageBox.critical(self, "Cannot open project", str(exc))
            return False
        except Exception as exc:  # noqa: BLE001
            logger.error("unexpected error opening %s", path, exc_info=exc)
            if report_errors:
                QMessageBox.critical(self, "Cannot open project", f"{exc}")
            return False

        self.dataset_service.set_project(project)
        self._after_project_loaded(path)
        self.toasts.success(f"Opened {path.name}")
        return True

    def _after_project_loaded(self, path: Path) -> None:
        self._settings.add_recent_project(path)
        self._settings.last_project_dir = path.parent
        self._rebuild_recent_menu()
        self._restore_project_ui_state()

    def save_project(self) -> bool:
        project = self.dataset_service.project
        if not project.is_saved:
            return self.save_project_as()
        return self._write_project(project.file_path)

    def save_project_as(self) -> bool:
        project = self.dataset_service.project
        start = project.file_path or (
            (self._settings.last_project_dir or Path.home()) / f"{project.name}{PROJECT_FILE_EXTENSION}"
        )
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", str(start), PROJECT_FILE_FILTER
        )
        if not selected:
            return False
        path = Path(selected)
        if path.suffix.lower() != PROJECT_FILE_EXTENSION:
            path = path.with_suffix(PROJECT_FILE_EXTENSION)
        return self._write_project(path)

    def _write_project(self, path: Path | None) -> bool:
        self._flush_pending_edits()
        project = self.dataset_service.project
        try:
            saved_path = self.project_service.save(project, path)
        except Exception as exc:  # noqa: BLE001
            logger.error("save failed", exc_info=exc)
            QMessageBox.critical(self, "Cannot save project", f"{exc}")
            return False
        self.dataset_service.mark_saved()
        self._settings.add_recent_project(saved_path)
        self._settings.last_project_dir = saved_path.parent
        self._rebuild_recent_menu()
        self._update_title()
        self.toasts.success(f"Saved {saved_path.name}")
        return True

    def _confirm_discard_changes(self, action_description: str) -> bool:
        """Save / Discard / Cancel before losing work (spec 42)."""
        if not self.dataset_service.has_unsaved_changes:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved changes")
        box.setText("This project has unsaved changes.")
        box.setInformativeText(f"Save them before {action_description}?")
        box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        choice = box.exec()
        if choice == QMessageBox.StandardButton.Save:
            return self.save_project()
        return choice == QMessageBox.StandardButton.Discard

    def _ask_recover_autosave(self, project_path: Path, autosave_path: Path) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Unsaved changes found")
        box.setText(f"An autosave newer than {project_path.name} was found.")
        box.setInformativeText(
            "This usually means the application closed unexpectedly.\n\n"
            "Recover the autosaved changes, or open the saved project as-is?"
        )
        recover = box.addButton("Recover autosave", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Open saved version", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is recover

    def _rebuild_recent_menu(self) -> None:
        self._recent_menu.clear()
        recents = self._settings.recent_projects()
        if not recents:
            empty = self._recent_menu.addAction("No recent projects")
            empty.setEnabled(False)
            return
        for path in recents:
            action = self._recent_menu.addAction(path.name)
            action.setToolTip(str(path))
            action.triggered.connect(lambda _c=False, p=path: self.open_project(p))
        self._recent_menu.addSeparator()
        clear = self._recent_menu.addAction("Clear list")
        clear.triggered.connect(
            lambda: (self._settings.clear_recent_projects(), self._rebuild_recent_menu())
        )

    # ==================================================================
    # Dialog handlers
    # ==================================================================

    def open_import_dialog(self, paths: list[Path] | None = None) -> None:
        service = self._get_import_service()
        if service is None:
            return
        try:
            from app.ui.dialogs.import_dialog import ImportDialog

            dialog = ImportDialog(
                self.dataset_service, self._theme.tokens, self, initial_paths=paths
            )
            dialog.exec()
        except Exception as exc:  # noqa: BLE001
            logger.error("import dialog failed", exc_info=exc)
            QMessageBox.critical(self, "Import failed", f"{exc}")
        self._update_status()

    def open_export_dialog(self) -> None:
        if self.dataset_service.image_count == 0:
            self.toasts.warning("There is nothing to export yet — import some images first.")
            return
        self._flush_pending_edits()
        try:
            from app.ui.dialogs.export_dialog import ExportDialog

            dialog = ExportDialog(
                self.dataset_service,
                self.export_service,
                self._theme.tokens,
                self,
                validation_report=self._validation_report,
            )
            if hasattr(dialog, "validationRequested"):
                dialog.validationRequested.connect(self.run_validation)
            dialog.exec()
        except Exception as exc:  # noqa: BLE001
            logger.error("export dialog failed", exc_info=exc)
            QMessageBox.critical(self, "Export failed", f"{exc}")

    def open_schema_manager(self) -> None:
        try:
            from app.ui.dialogs.schema_manager import SchemaManagerDialog

            dialog = SchemaManagerDialog(self.dataset_service, self._theme.tokens, self)
            if dialog.exec():
                self.toasts.success("Schema updated")
        except Exception as exc:  # noqa: BLE001
            logger.error("schema manager failed", exc_info=exc)
            QMessageBox.critical(self, "Schema Manager", f"{exc}")

    def open_settings(self, section: str | None = None) -> None:
        try:
            from app.ui.dialogs.settings_dialog import SettingsDialog

            dialog = SettingsDialog(self._settings, self.dataset_service, self._theme.tokens, self)
            if section and hasattr(dialog, "show_section"):
                dialog.show_section(section)
            if hasattr(dialog, "themeChangeRequested"):
                dialog.themeChangeRequested.connect(self._theme.set_mode)
            if hasattr(dialog, "uiScaleChangeRequested"):
                dialog.uiScaleChangeRequested.connect(self._theme.set_scale)
            if dialog.exec():
                self._on_settings_changed()
        except Exception as exc:  # noqa: BLE001
            logger.error("settings dialog failed", exc_info=exc)
            QMessageBox.critical(self, "Settings", f"{exc}")

    def open_statistics(self) -> None:
        stats = self._get_statistics_service()
        if stats is None:
            return
        try:
            from app.ui.dialogs.statistics_dialog import StatisticsDialog

            dialog = StatisticsDialog(
                self.dataset_service,
                stats,
                self._theme.tokens,
                self,
                validation_report=self._validation_report,
            )
            dialog.exec()
        except Exception as exc:  # noqa: BLE001
            logger.error("statistics dialog failed", exc_info=exc)
            QMessageBox.critical(self, "Statistics", f"{exc}")

    def open_duplicates(self) -> None:
        self.open_statistics()

    def open_augmentation(self) -> None:
        """Configure the augmentation pipeline used when exporting."""
        try:
            from app.ui.dialogs.augmentation_dialog import AugmentationDialog

            dialog = AugmentationDialog(self.dataset_service, self._theme.tokens, self)
            if dialog.exec():
                pipeline = self.dataset_service.project.augmentation
                self.toasts.success(f"Augmentation updated — {pipeline.describe()}")
        except Exception as exc:  # noqa: BLE001
            logger.error("augmentation dialog failed", exc_info=exc)
            QMessageBox.critical(self, "Image Augmentation", f"{exc}")

    def open_model_manager(self) -> None:
        model_service = self._get_model_service()
        try:
            from app.ui.dialogs.model_manager import ModelManagerDialog

            dialog = ModelManagerDialog(
                self.dataset_service, model_service, self._theme.tokens, self
            )
            dialog.exec()
            self._update_model_status()
        except Exception as exc:  # noqa: BLE001
            logger.error("model manager failed", exc_info=exc)
            QMessageBox.critical(self, "Model Servers", f"{exc}")

    def open_prompt_manager(self) -> None:
        try:
            from app.ui.dialogs.prompt_manager import PromptManagerDialog

            PromptManagerDialog(self.dataset_service, self._theme.tokens, self).exec()
        except Exception as exc:  # noqa: BLE001
            logger.error("prompt manager failed", exc_info=exc)
            QMessageBox.critical(self, "Prompt Templates", f"{exc}")

    def open_about(self) -> None:
        try:
            from app.ui.dialogs.about_dialog import AboutDialog

            AboutDialog(self._theme.tokens, self).exec()
        except Exception:  # noqa: BLE001
            QMessageBox.about(
                self,
                f"About {APP_NAME}",
                f"{APP_NAME} {APP_VERSION}\n\nA dataset preparation and annotation studio "
                f"for vision-language models.\n\nLog file:\n{log_file_path()}",
            )

    def open_log_folder(self) -> None:
        folder = log_file_path().parent
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.toasts.warning(f"Could not open {folder}")

    # ==================================================================
    # Dataset operations
    # ==================================================================

    def run_validation(self) -> None:
        service = self._get_validation_service()
        panel = self._ensure_validation_panel()
        if service is None:
            return
        self._validation_dock.show()
        self._flush_pending_edits()
        if panel is not None and hasattr(panel, "run_validation"):
            panel.run_validation()
        else:
            try:
                service.run_async(self.dataset_service.project)
            except Exception as exc:  # noqa: BLE001
                self.toasts.error(f"Validation failed to start: {exc}")

    def _on_validation_finished(self, report: Any) -> None:
        self._validation_report = report
        errors = getattr(report, "error_count", 0)
        warnings = getattr(report, "warning_count", 0)
        if errors:
            self.toasts.error(f"{errors} validation error(s), {warnings} warning(s)")
        elif warnings:
            self.toasts.warning(f"No errors · {warnings} warning(s) found")
        else:
            self.toasts.success("Validation passed with no issues")
        self.browser.refresh()

    def _navigate_to_issue(self, image_id: str, annotation_id: object) -> None:
        if self._mode is WorkspaceMode.DATASET:
            self.set_workspace_mode(WorkspaceMode.ANNOTATE)
        if self.dataset_service.set_current_image_id(image_id) and isinstance(annotation_id, str):
            QTimer.singleShot(
                0, lambda: self.dataset_service.select_annotation(annotation_id)
            )

    def clear_dataset(self) -> None:
        count = self.dataset_service.image_count
        if count == 0:
            return
        confirm = QMessageBox.question(
            self,
            "Remove all images",
            f"Remove all {count:,} images from this project?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        self.dataset_service.clear_dataset()
        self.image_service.clear_cache()
        self.toasts.info(f"Removed {count:,} images (no files were deleted)")

    # ==================================================================
    # Annotation operations
    # ==================================================================

    def focus_search(self) -> None:
        """Ctrl+F: jump to the browser's search box."""
        self.browser.focus_search()

    def fit_image(self) -> None:
        self.canvas_panel.fit_to_window()

    def set_tool(self, tool: CanvasTool) -> None:
        self.canvas_panel.set_tool(tool)
        mapping = {
            CanvasTool.SELECT: "select_tool",
            CanvasTool.CREATE_BOX: "create_box",
            CanvasTool.PAN: "pan_tool",
        }
        for candidate, key in mapping.items():
            action = self._actions.get(key)
            if action is not None:
                action.setChecked(candidate is tool)

    def _on_create_box(self, bbox: object) -> None:
        if not isinstance(bbox, BBox):
            return
        annotation = self.dataset_service.create_annotation(bbox)
        if annotation is not None:
            self.toasts.info("Object created — fill in its fields on the right")
            # Drawing one box usually means drawing several; stay in the tool.

    def delete_selection(self) -> None:
        annotation_id = self.dataset_service.selected_annotation_id
        if annotation_id is None:
            return
        if self._settings.confirm_annotation_delete:
            annotation = self.dataset_service.selected_annotation
            label = annotation.display_label() if annotation else "this object"
            confirm = QMessageBox.question(
                self,
                "Delete annotation",
                f"Delete “{label}”?\n\nThis can be undone with Ctrl+Z.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
        self.dataset_service.delete_annotation(annotation_id)

    def duplicate_selection(self) -> None:
        annotation_id = self.dataset_service.selected_annotation_id
        if annotation_id:
            self.dataset_service.duplicate_annotation(annotation_id)

    def copy_selection(self) -> None:
        annotation_id = self.dataset_service.selected_annotation_id
        if annotation_id is None:
            return
        count = self.dataset_service.copy_annotations([annotation_id])
        if count:
            self.toasts.info(f"Copied {count} annotation")

    def paste_annotations(self) -> None:
        count = self.dataset_service.paste_annotations()
        if count:
            self.toasts.success(f"Pasted {count} annotation(s)")
        elif self.dataset_service.clipboard_size == 0:
            self.toasts.info("Clipboard is empty — copy an annotation first")

    def set_review_state(self, state: ReviewState) -> None:
        annotation_id = self.dataset_service.selected_annotation_id
        if annotation_id:
            self.dataset_service.set_annotation_review_state(annotation_id, state)
        else:
            self.dataset_service.set_review_state(state)
        self.toasts.info(f"Marked {state.label}")
        if self._mode is WorkspaceMode.REVIEW and state is not ReviewState.UNREVIEWED:
            # In review mode, a verdict advances to the next item automatically.
            QTimer.singleShot(120, self.next_image)

    def next_image(self) -> None:
        if not self.dataset_service.next_image(visible_ids=self.browser.visible_ids()):
            self.toasts.info("Already at the last image")

    def previous_image(self) -> None:
        if not self.dataset_service.previous_image(visible_ids=self.browser.visible_ids()):
            self.toasts.info("Already at the first image")

    # ==================================================================
    # AI
    # ==================================================================

    def _active_ai_panel(self) -> Any:
        panel = self._ensure_ai_panel()
        if panel is not None:
            self._ai_dock.show()
            self._ai_dock.raise_()
        return panel

    def ai_analyze_image(self) -> None:
        panel = self._active_ai_panel()
        if panel is not None and hasattr(panel, "analyze_current_image"):
            panel.analyze_current_image()

    def ai_analyze_object(self) -> None:
        panel = self._active_ai_panel()
        if panel is not None and hasattr(panel, "analyze_selected_object"):
            panel.analyze_selected_object()

    def ai_batch(self) -> None:
        panel = self._active_ai_panel()
        if panel is not None and hasattr(panel, "show_batch_options"):
            panel.show_batch_options()

    def test_model_connection(self) -> None:
        model_service = self._get_model_service()
        if model_service is None:
            return
        config = self.dataset_service.project.active_model()
        if config is None:
            self.toasts.warning("No model server configured — add one first")
            self.open_model_manager()
            return
        self.open_model_manager()

    def _on_inspector_ai_action(self, action: str, annotation_id: object) -> None:
        panel = self._active_ai_panel()
        if panel is None:
            return
        handler = {
            "improve": "improve_analysis",
            "regenerate": "analyze_selected_object",
            "summarize": "summarize_annotation",
        }.get(action)
        if handler and hasattr(panel, handler):
            getattr(panel, handler)()

    def _on_analysis_finished(self, result: Any) -> None:
        if getattr(result, "ok", False):
            self._on_suggestion_ready(result)
        else:
            self.toasts.error(f"Analysis failed: {getattr(result, 'error', 'unknown error')}")

    def _on_suggestion_ready(self, result: Any) -> None:
        """Never applies anything: it opens the human-review diff (spec 31)."""
        record = self.dataset_service.dataset.by_id(getattr(result, "image_id", "")) or self.dataset_service.current_image
        if record is None:
            return
        try:
            from app.ui.dialogs.diff_dialog import SuggestionDiffDialog

            dialog = SuggestionDiffDialog(
                self.dataset_service,
                record.annotations,
                getattr(result, "suggestion", None),
                self._theme.tokens,
                self,
                analysis_mode=getattr(result, "analysis_mode", None),
                model_name=getattr(result, "model_name", ""),
            )
            dialog.exec()
        except Exception as exc:  # noqa: BLE001
            logger.error("diff dialog failed", exc_info=exc)
            QMessageBox.critical(self, "AI suggestion", f"{exc}")

    def _on_capabilities_changed(self, _server_id: str, _capabilities: Any) -> None:
        self._update_model_status()

    def _on_model_busy(self, busy: bool) -> None:
        chip = self._status_chips["model"]
        chip.setProperty("tone", "warning" if busy else "")
        style = chip.style()
        if style is not None:
            style.unpolish(chip)
            style.polish(chip)
        if busy:
            chip.setText("AI: analyzing…")
        else:
            self._update_model_status()

    def _update_model_status(self) -> None:
        chip = self._status_chips["model"]
        config = self.dataset_service.project.active_model()
        if config is None:
            chip.setText("AI: not configured")
            chip.setToolTip("Add a model server under Model → Model Servers")
            return
        capabilities = None
        if self._model_service is not None:
            try:
                capabilities = self._model_service.capabilities(config.id)
            except Exception:  # noqa: BLE001
                capabilities = None
        if capabilities is None:
            chip.setText(f"AI: {config.name} (untested)")
            chip.setToolTip(f"{config.base_url}\nRun Model → Test Connection")
        elif getattr(capabilities, "connected", False):
            vision = "vision" if getattr(capabilities, "supports_vision", False) else "text-only"
            chip.setText(f"AI: {config.name} · {vision}")
            chip.setToolTip(capabilities.summary_line())
        else:
            chip.setText(f"AI: {config.name} · offline")
            chip.setToolTip(getattr(capabilities, "error", "") or "Not connected")

    # ==================================================================
    # Workspace modes
    # ==================================================================

    def set_workspace_mode(self, mode: WorkspaceMode) -> None:
        self._mode = mode
        for candidate, button in self._mode_buttons.items():
            button.setChecked(candidate is mode)
        action = self._mode_actions.get(mode)
        if action is not None:
            action.setChecked(True)

        if mode is WorkspaceMode.DATASET:
            self._dataset_page.refresh()
            self._stack.setCurrentWidget(self._dataset_page)
            self._ai_dock.hide()
            self._validation_dock.hide()
        else:
            self._stack.setCurrentWidget(self._splitter)
            if mode is WorkspaceMode.REVIEW:
                # Review is about verifying existing results, so the AI panel
                # and the review shortcuts come forward.
                panel = self._ensure_ai_panel()
                if panel is not None:
                    self._ai_dock.show()
                self.canvas_panel.set_tool(CanvasTool.SELECT)
                self.set_tool(CanvasTool.SELECT)
            else:
                self._ai_dock.hide()
        self.dataset_service.project.ui_state.workspace_mode = mode

    def toggle_theme(self) -> None:
        self._theme.toggle_mode()
        self._settings.theme_mode = self._theme.mode

    def _on_theme_changed(self, tokens: Any) -> None:
        application = QApplication.instance()
        if application is not None:
            self._theme.apply(application)
        set_default_icon_color(tokens.text_secondary)
        for widget in (self.browser, self.canvas_panel, self.inspector, self._dataset_page):
            if hasattr(widget, "set_tokens"):
                widget.set_tokens(tokens)
        for dock in (self._ai_dock, self._validation_dock):
            child = dock.widget()
            if hasattr(child, "set_tokens"):
                child.set_tokens(tokens)
        self.inspector.set_mono_font(self._theme.mono_font())
        for action in self._actions.values():
            action.setIcon(action.icon())
        self.themeChanged.emit(tokens)

    def _on_settings_changed(self) -> None:
        settings = self._settings
        self.toasts.set_enabled(settings.show_toasts)
        self.toasts.set_default_duration(settings.toast_duration_ms)
        self.autosave_service.set_enabled(settings.autosave_enabled)
        self.autosave_service.set_interval(settings.autosave_interval_seconds)
        self.browser.set_thumbnail_size(settings.thumbnail_size)
        self.image_service.set_thumbnail_limit(settings.thumbnail_cache_limit)
        self.canvas_panel.set_minimap_visible(settings.minimap_enabled)
        self.canvas_panel.set_crop_viewer_visible(settings.crop_viewer_enabled)
        self.canvas_panel.set_badges_visible(settings.canvas_show_labels)
        self._apply_shortcuts()

    # ==================================================================
    # Context menus
    # ==================================================================

    def _show_box_context_menu(self, annotation_id: str, global_pos: Any) -> None:
        """Right-click on a bounding box (spec 49)."""
        self.dataset_service.select_annotation(annotation_id)
        menu = QMenu(self)
        menu.addAction(icon("edit", size=16), "Edit Annotation", self._focus_inspector)
        menu.addAction(icon("duplicate", size=16), "Duplicate", self.duplicate_selection)
        menu.addAction(icon("copy", size=16), "Copy", self.copy_selection)
        menu.addAction(icon("delete", size=16), "Delete", self.delete_selection)
        menu.addSeparator()
        menu.addAction(
            icon("approve", size=16),
            "Mark Reviewed",
            lambda: self.set_review_state(ReviewState.REVIEWED),
        )
        menu.addAction(icon("crop", size=16), "Zoom to Object", self.canvas_panel.zoom_to_selection)
        menu.addSeparator()
        menu.addAction(icon("ai", size=16), "Ask AI About Selection", self.ai_analyze_object)
        menu.exec(_as_point(global_pos))

    def _show_canvas_context_menu(self, global_pos: Any, scene_pos: Any) -> None:
        """Right-click on the image itself (spec 49)."""
        menu = QMenu(self)
        menu.addAction(
            icon("draw_box", size=16),
            "Create Bounding Box",
            lambda: self.set_tool(CanvasTool.CREATE_BOX),
        )
        menu.addAction(icon("fit", size=16), "Fit Image", self.canvas_panel.fit_to_window)
        menu.addAction(icon("zoom_100", size=16), "Actual Size", self.canvas_panel.zoom_to_actual)
        menu.addSeparator()
        menu.addAction(icon("ai", size=16), "AI Analyze", self.ai_analyze_image)
        menu.addAction(
            icon("approve", size=16),
            "Mark Reviewed",
            lambda: self.dataset_service.set_review_state(ReviewState.REVIEWED),
        )
        menu.addSeparator()
        menu.addAction(icon("folder", size=16), "Open File Location", self._reveal_current_image)
        menu.exec(_as_point(global_pos))

    def _show_image_context_menu(self, image_id: str, global_pos: Any) -> None:
        record = self.dataset_service.dataset.by_id(image_id)
        if record is None:
            return
        menu = QMenu(self)
        menu.addAction(
            icon("image", size=16),
            "Open Image",
            lambda: self.dataset_service.set_current_image_id(image_id),
        )
        menu.addAction(icon("ai", size=16), "AI Analyze", self.ai_analyze_image)
        menu.addSeparator()
        for state, label in (
            (ReviewState.APPROVED, "Mark Approved"),
            (ReviewState.UNREVIEWED, "Mark Needs Review"),
            (ReviewState.REJECTED, "Mark Rejected"),
        ):
            menu.addAction(
                label,
                lambda s=state, i=image_id: self.dataset_service.set_review_state(s, image_id=i),
            )
        menu.addSeparator()
        menu.addAction(
            icon("folder", size=16),
            "Open File Location",
            lambda: self._reveal_path(record.file_path),
        )
        menu.addAction(
            icon("delete", size=16),
            "Remove From Project",
            lambda: self._remove_image(image_id),
        )
        menu.exec(_as_point(global_pos))

    def _remove_image(self, image_id: str) -> None:
        record = self.dataset_service.dataset.by_id(image_id)
        if record is None:
            return
        confirm = QMessageBox.question(
            self,
            "Remove image",
            f"Remove {record.file_name} from the project?\n\nThe file on disk is not deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self.dataset_service.remove_image(image_id)

    def _reveal_current_image(self) -> None:
        record = self.dataset_service.current_image
        if record is not None:
            self._reveal_path(record.file_path)

    def _reveal_path(self, path: Path) -> None:
        target = path if path.exists() else path.parent
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.parent if target.is_file() else target))):
            self.toasts.warning(f"Could not open {target}")

    def _focus_inspector(self) -> None:
        self.inspector.setFocus()
        self.inspector.raise_()

    # ==================================================================
    # Status
    # ==================================================================

    def _on_current_image_changed(self, record: ImageRecord | None, _index: int) -> None:
        self._update_status()
        self._refresh_actions()
        if record is not None:
            self.dataset_service.project.ui_state.last_image_id = record.id

    def _on_project_changed(self, _project: Project) -> None:
        self._update_title()
        self._update_status()
        self._update_model_status()
        self._rebuild_recent_menu()
        self._validation_report = None
        self._refresh_actions()

    def _on_dirty_changed(self, dirty: bool) -> None:
        chip = self._status_chips["dirty"]
        chip.setText("Modified" if dirty else "Saved")
        chip.setProperty("tone", "warning" if dirty else "success")
        style = chip.style()
        if style is not None:
            style.unpolish(chip)
            style.polish(chip)
        self._update_title()
        self._refresh_actions()

    def _on_zoom_changed(self, factor: float) -> None:
        self._status_chips["zoom"].setText(f"Zoom {factor * 100:.0f}%")

    def _on_status_message(self, message: str, severity: str) -> None:
        self.toasts.from_severity(message, severity)
        self.statusBar().showMessage(message, 4000)

    def _update_status(self) -> None:
        service = self.dataset_service
        record = service.current_image
        total = service.image_count

        if record is None:
            self._status_chips["position"].setText("No images" if total == 0 else "—")
            self._status_chips["dimensions"].setText("—")
            self._status_chips["objects"].setText("Objects: 0")
        else:
            self._status_chips["position"].setText(
                f"Image {service.current_index + 1:,} / {total:,}"
            )
            self._status_chips["dimensions"].setText(record.dimension_text)
            self._status_chips["objects"].setText(f"Objects: {record.annotation_count}")

    def _update_title(self) -> None:
        project = self.dataset_service.project
        marker = "• " if self.dataset_service.has_unsaved_changes else ""
        self.setWindowTitle(f"{marker}{project.display_name} — {APP_NAME}")

    def _refresh_actions(self) -> None:
        has_images = self.dataset_service.image_count > 0
        has_selection = self.dataset_service.selected_annotation_id is not None
        has_image = self.dataset_service.current_image is not None

        for key in ("export", "validate", "statistics", "duplicates", "clear_dataset"):
            self._actions[key].setEnabled(has_images)
        for key in ("delete_box", "duplicate", "copy", "ai_analyze_object"):
            self._actions[key].setEnabled(has_selection)
        for key in ("approve", "needs_review", "reject"):
            self._actions[key].setEnabled(has_image)
        for key in ("fit_image", "zoom_100", "zoom_in", "zoom_out", "create_box", "ai_analyze"):
            self._actions[key].setEnabled(has_image)
        self._actions["zoom_selection"].setEnabled(has_selection)
        self._actions["paste"].setEnabled(self.dataset_service.clipboard_size > 0 and has_image)
        self._actions["save"].setEnabled(True)

    def _flush_pending_edits(self) -> None:
        """Commit debounced text edits, then autosave if the image is dirty."""
        try:
            self.inspector.flush_pending_edits()
        except Exception:  # noqa: BLE001
            pass
        if self._settings.autosave_enabled and self.dataset_service.has_unsaved_changes:
            try:
                self.autosave_service.save_before_navigation()
            except Exception as exc:  # noqa: BLE001
                logger.warning("autosave on navigation failed: %s", exc)

    # ==================================================================
    # Layout persistence
    # ==================================================================

    def _restore_layout(self) -> None:
        geometry, state = self._settings.window_state()
        if geometry:
            self.restoreGeometry(geometry)
        if state:
            self.restoreState(state)
        sizes = self._settings.splitter("main")
        if sizes and len(sizes) == 3:
            self._splitter.setSizes(sizes)

    def _restore_project_ui_state(self) -> None:
        ui_state = self.dataset_service.project.ui_state
        if ui_state.main_splitter_sizes and len(ui_state.main_splitter_sizes) == 3:
            self._splitter.setSizes(ui_state.main_splitter_sizes)
        try:
            self.browser.set_filter(BrowserFilter(ui_state.browser_filter))
        except (ValueError, TypeError):
            pass
        self.browser.set_search_query(ui_state.search_query or "")
        self.canvas_panel.set_minimap_visible(ui_state.show_minimap)
        self.canvas_panel.set_crop_viewer_visible(ui_state.show_crop_viewer)
        self.canvas_panel.set_badges_visible(ui_state.show_labels_on_canvas)
        self.set_workspace_mode(ui_state.workspace_mode)

    def _persist_ui_state(self) -> None:
        ui_state = self.dataset_service.project.ui_state
        ui_state.main_splitter_sizes = self._splitter.sizes()
        ui_state.browser_filter = self.browser.current_filter
        ui_state.search_query = self.browser.search_query
        ui_state.workspace_mode = self._mode
        record = self.dataset_service.current_image
        if record is not None:
            ui_state.last_image_id = record.id
        self._settings.save_window_state(
            bytes(self.saveGeometry()), bytes(self.saveState())
        )
        self._settings.save_splitter("main", self._splitter.sizes())

    # ==================================================================
    # Drag and drop (spec 8)
    # ==================================================================

    def _install_drop_zones(self) -> None:
        """Accept dropped images/folders/JSON anywhere, with a visible overlay."""
        try:
            from app.ui.dialogs.import_dialog import install_drop_zone
        except Exception as exc:  # noqa: BLE001 - drag/drop is a convenience
            logger.warning("drag and drop unavailable: %s", exc)
            return
        self._drop_zones = [
            install_drop_zone(target, self.open_import_dialog)
            for target in (self.browser, self.canvas_panel)
        ]

    # ==================================================================
    # Shutdown
    # ==================================================================

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._suppress_close_prompt:
            self._flush_pending_edits()
            if not self._confirm_discard_changes("closing"):
                event.ignore()
                return
        try:
            self._persist_ui_state()
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not persist UI state: %s", exc)
        self.shutdown()
        event.accept()

    def shutdown(self) -> None:
        """Stop timers and background pools so Qt exits cleanly."""
        for stopper in (
            lambda: self.autosave_service.stop(),
            lambda: self.export_service.cancel(),
            lambda: self.image_service.shutdown(),
        ):
            try:
                stopper()
            except Exception:  # noqa: BLE001
                pass
        for service in (self._model_service, self._validation_service, self._statistics_service):
            if service is None:
                continue
            for name in ("cancel_all", "cancel", "shutdown"):
                method = getattr(service, name, None)
                if callable(method):
                    try:
                        method()
                    except Exception:  # noqa: BLE001
                        pass
                    break


# ---------------------------------------------------------------------------
# Supporting widgets
# ---------------------------------------------------------------------------


class _PlaceholderDock(QWidget):
    """Shown while an optional panel has not been constructed yet."""

    def __init__(self, message: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel(message, self)
        label.setProperty("role", "muted")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        layout.addWidget(label)


class _DatasetModePage(QWidget):
    """The DATASET workspace: statistics, validation and schema entry points."""

    def __init__(self, window: MainWindow, tokens: Any) -> None:
        super().__init__(window)
        self._window = window
        self._tokens = tokens

        from app.ui.widgets.common import Card, SectionHeader, StatCard

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        heading = QLabel("Dataset", self)
        heading.setProperty("role", "heading")
        layout.addWidget(heading)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        self._cards = {
            key: StatCard(label, "0", self)
            for key, label in (
                ("images", "Images"),
                ("annotated", "Annotated"),
                ("objects", "Objects"),
                ("errors", "Validation errors"),
                ("ai", "AI generated"),
            )
        }
        for card in self._cards.values():
            cards_row.addWidget(card)
        cards_row.addStretch(1)
        layout.addLayout(cards_row)

        actions = Card(self, margins=(16, 14, 16, 14), spacing=10)
        actions.add(SectionHeader("Dataset tools", actions))
        row = QHBoxLayout()
        row.setSpacing(8)
        from PyQt6.QtWidgets import QPushButton

        for text, icon_name, handler, primary in (
            ("Import…", "import", window.open_import_dialog, True),
            ("Schema Manager…", "schema", window.open_schema_manager, False),
            ("Validate", "validate", window.run_validation, False),
            ("Statistics…", "stats", window.open_statistics, False),
            ("Export…", "export", window.open_export_dialog, False),
        ):
            button = QPushButton(text, actions)
            button.setIcon(icon(icon_name, size=16))
            if primary:
                button.setProperty("variant", "primary")
            button.clicked.connect(lambda _c=False, h=handler: h())
            row.addWidget(button)
        row.addStretch(1)
        actions.add_layout(row)
        layout.addWidget(actions)

        self._summary = QLabel("", self)
        self._summary.setProperty("role", "caption")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)
        layout.addStretch(1)

    def set_tokens(self, tokens: Any) -> None:
        self._tokens = tokens

    def refresh(self) -> None:
        service = self._window.dataset_service
        dataset = service.dataset
        annotated = sum(1 for record in dataset.images if record.is_annotated)
        ai_generated = sum(1 for record in dataset.images if record.is_ai_generated)
        errors = sum(record.error_count for record in dataset.images)

        self._cards["images"].set_value(f"{len(dataset):,}")
        self._cards["annotated"].set_value(f"{annotated:,}")
        self._cards["objects"].set_value(f"{dataset.total_annotations:,}")
        self._cards["errors"].set_value(f"{errors:,}")
        self._cards["errors"].set_tone("error" if errors else "success")
        self._cards["ai"].set_value(f"{ai_generated:,}")

        project = service.project
        location = str(project.file_path) if project.file_path else "not saved yet"
        self._summary.setText(
            f"Project: {project.display_name}  ·  {location}\n"
            f"Schema: {project.schema_def.name} with "
            f"{len(project.schema_def.fields)} field(s)  ·  "
            f"{len(project.model_servers)} model server(s) configured"
        )


def _as_point(value: Any):
    """Normalise a QPoint/QPointF from a signal into a QPoint for ``exec``."""
    from PyQt6.QtCore import QPoint, QPointF

    if isinstance(value, QPointF):
        return value.toPoint()
    if isinstance(value, QPoint):
        return value
    return QPoint(0, 0)
