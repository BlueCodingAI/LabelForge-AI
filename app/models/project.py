"""Project model: the persistent unit of work (``*.lfproj``).

A project owns the dataset, the schema, model presets, prompt templates, UI
state and export configuration. Image *pixels* are never copied into the
project; only paths are stored.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from app.constants import (
    DEFAULT_AUTOSAVE_INTERVAL_SECONDS,
    DEFAULT_BATCH_CONCURRENCY,
    MAX_AI_HISTORY_ENTRIES,
    PROJECT_FORMAT_VERSION,
    BrowserFilter,
    ExportFormat,
    WorkspaceMode,
)
from app.models.annotation import new_id, utc_now
from app.models.augmentation import AugmentationPipeline, default_pipeline
from app.models.dataset import Dataset
from app.models.model_config import (
    AIHistoryEntry,
    ModelServerConfig,
    PromptLibrary,
    default_prompt_library,
)
from app.models.schema import DatasetSchema, default_schema

__all__ = [
    "ExportConfig",
    "UIState",
    "SourceFolder",
    "Project",
    "DEFAULT_CONVERSATION_INSTRUCTION",
]

DEFAULT_CONVERSATION_INSTRUCTION = (
    "<image>\nAnalyze this image and return structured annotation."
)


class SourceFolder(BaseModel):
    """A folder the dataset was imported from, remembered for re-scans."""

    path: Path
    recursive: bool = True
    added_at: datetime = Field(default_factory=utc_now)

    @field_validator("path", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        return value if isinstance(value, Path) else Path(str(value))

    @field_serializer("path")
    def _dump(self, value: Path) -> str:
        return str(value)


class ExportConfig(BaseModel):
    """Everything the export dialog needs to remember between runs."""

    model_config = ConfigDict(validate_assignment=True)

    output_folder: Path | None = None
    format: ExportFormat = ExportFormat.IMAGES_AND_JSON

    copy_images: bool = True
    images_subfolder: str = "images"
    annotations_subfolder: str = "annotations"

    #: Emit ``_metadata`` provenance blocks into exported records.
    include_provenance: bool = False

    #: Round bbox coordinates to whole pixels on export.
    integer_bbox: bool = True

    #: Skip images that carry no annotations.
    skip_unannotated: bool = False

    #: Only export records whose review state is approved/reviewed.
    only_reviewed: bool = False

    #: Write ``dataset_manifest.json`` describing the export run.
    write_manifest: bool = True

    #: Generate augmented copies during export. Off unless the user turns it
    #: on in the augmentation editor; the pipeline itself lives on the project
    #: so it survives between exports.
    augment_on_export: bool = False

    #: Refuse to export while validation errors remain.
    block_on_errors: bool = True

    pretty_print: bool = True

    # VLM conversation export
    conversation_instruction: str = DEFAULT_CONVERSATION_INSTRUCTION
    conversation_human_role: str = "human"
    conversation_assistant_role: str = "gpt"
    conversation_image_prefix: str = "images"
    conversation_system_prompt: str = ""

    @field_validator("output_folder", mode="before")
    @classmethod
    def _coerce_folder(cls, value: Any) -> Any:
        if value is None or isinstance(value, Path):
            return value
        text = str(value).strip()
        return Path(text) if text else None

    @field_serializer("output_folder")
    def _dump_folder(self, value: Path | None) -> str | None:
        return str(value) if value is not None else None


class UIState(BaseModel):
    """Session layout restored on project open."""

    model_config = ConfigDict(validate_assignment=True)

    window_geometry: str | None = None
    window_state: str | None = None
    main_splitter_sizes: list[int] = Field(default_factory=list)
    right_splitter_sizes: list[int] = Field(default_factory=list)
    workspace_mode: WorkspaceMode = WorkspaceMode.ANNOTATE
    browser_filter: BrowserFilter = BrowserFilter.ALL
    search_query: str = ""
    last_image_id: str | None = None
    thumbnail_size: int = 96
    show_minimap: bool = True
    show_crop_viewer: bool = True
    show_labels_on_canvas: bool = True
    active_model_id: str | None = None

    #: Field values pre-set by the user and applied to the *next* box drawn.
    #: Kept in UI state rather than on the schema because they are a working
    #: preference, not part of the dataset's definition.
    new_annotation_defaults: dict[str, Any] = Field(default_factory=dict)


class Project(BaseModel):
    """The complete state of one annotation project."""

    model_config = ConfigDict(validate_assignment=True)

    format_version: int = PROJECT_FORMAT_VERSION
    id: str = Field(default_factory=new_id)
    name: str = "Untitled Project"
    created_at: datetime = Field(default_factory=utc_now)
    modified_at: datetime = Field(default_factory=utc_now)

    #: Absolute path of the ``.lfproj`` file. ``None`` until first save.
    file_path: Path | None = Field(default=None, exclude=True)

    schema_def: DatasetSchema = Field(default_factory=default_schema)
    dataset: Dataset = Field(default_factory=Dataset)
    source_folders: list[SourceFolder] = Field(default_factory=list)
    export_config: ExportConfig = Field(default_factory=ExportConfig)
    ui_state: UIState = Field(default_factory=UIState)
    augmentation: AugmentationPipeline = Field(default_factory=default_pipeline)

    model_servers: list[ModelServerConfig] = Field(default_factory=list)
    prompts: PromptLibrary = Field(default_factory=default_prompt_library)
    ai_history: list[AIHistoryEntry] = Field(default_factory=list)

    autosave_enabled: bool = True
    autosave_interval_seconds: int = DEFAULT_AUTOSAVE_INTERVAL_SECONDS
    batch_concurrency: int = DEFAULT_BATCH_CONCURRENCY

    #: Free-form project notes.
    description: str = ""

    #: True once the user has consented to overwriting imported source JSON.
    allow_source_overwrite: bool = False

    # -- transient ----------------------------------------------------------

    #: Not serialised: True when the project has unsaved structural changes.
    dirty: bool = Field(default=False, exclude=True)

    @field_validator("file_path", mode="before")
    @classmethod
    def _coerce_file_path(cls, value: Any) -> Any:
        if value is None or isinstance(value, Path):
            return value
        text = str(value).strip()
        return Path(text) if text else None

    # -- identity -----------------------------------------------------------

    @property
    def is_saved(self) -> bool:
        return self.file_path is not None

    @property
    def display_name(self) -> str:
        if self.file_path is not None:
            return self.file_path.stem
        return self.name

    @property
    def project_dir(self) -> Path | None:
        return self.file_path.parent if self.file_path is not None else None

    @property
    def has_unsaved_changes(self) -> bool:
        return self.dirty or self.dataset.has_unsaved_changes

    def touch(self) -> None:
        self.dirty = True
        self.modified_at = utc_now()

    def mark_saved(self) -> None:
        self.dirty = False
        self.dataset.mark_all_clean()

    # -- model servers ------------------------------------------------------

    def default_model(self) -> ModelServerConfig | None:
        for server in self.model_servers:
            if server.is_default:
                return server
        return self.model_servers[0] if self.model_servers else None

    def model_by_id(self, server_id: str | None) -> ModelServerConfig | None:
        if not server_id:
            return None
        for server in self.model_servers:
            if server.id == server_id:
                return server
        return None

    def active_model(self) -> ModelServerConfig | None:
        return self.model_by_id(self.ui_state.active_model_id) or self.default_model()

    def upsert_model(self, config: ModelServerConfig) -> None:
        servers = list(self.model_servers)
        for i, existing in enumerate(servers):
            if existing.id == config.id:
                servers[i] = config
                break
        else:
            servers.append(config)
        if config.is_default:
            for server in servers:
                if server.id != config.id:
                    server.is_default = False
        elif not any(s.is_default for s in servers):
            servers[0].is_default = True
        self.model_servers = servers
        self.touch()

    def remove_model(self, server_id: str) -> bool:
        remaining = [s for s in self.model_servers if s.id != server_id]
        if len(remaining) == len(self.model_servers):
            return False
        if remaining and not any(s.is_default for s in remaining):
            remaining[0].is_default = True
        self.model_servers = remaining
        if self.ui_state.active_model_id == server_id:
            self.ui_state.active_model_id = remaining[0].id if remaining else None
        self.touch()
        return True

    # -- AI history ---------------------------------------------------------

    def record_ai_history(self, entry: AIHistoryEntry) -> None:
        history = [entry, *self.ai_history][:MAX_AI_HISTORY_ENTRIES]
        self.ai_history = history

    def clear_ai_history(self) -> None:
        self.ai_history = []
        self.touch()

    # -- paths --------------------------------------------------------------

    def resolve_relative(self, path: Path | str) -> Path:
        """Resolve a possibly-relative stored path against the project folder."""
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        base = self.project_dir
        return (base / candidate) if base is not None else candidate.absolute()

    def relativize(self, path: Path | str) -> str:
        """Store paths relative to the project when they live under it."""
        candidate = Path(path)
        base = self.project_dir
        if base is None:
            return str(candidate)
        try:
            return str(candidate.relative_to(base)).replace("\\", "/")
        except ValueError:
            return str(candidate)

    def add_source_folder(self, path: Path | str, recursive: bool = True) -> None:
        folder = SourceFolder(path=Path(path), recursive=recursive)
        normalised = str(folder.path).casefold()
        for existing in self.source_folders:
            if str(existing.path).casefold() == normalised:
                return
        self.source_folders = [*self.source_folders, folder]
        self.touch()
