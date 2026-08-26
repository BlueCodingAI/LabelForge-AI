"""Application-wide constants, enumerations and default values.

This module deliberately avoids Qt and third-party imports so that it can be
consumed by both the UI layer and headless unit tests.
"""

from __future__ import annotations

from enum import Enum
from typing import Final

# ---------------------------------------------------------------------------
# Application identity
# ---------------------------------------------------------------------------

APP_NAME: Final[str] = "LabelForge AI"
APP_SHORT_NAME: Final[str] = "LabelForge"
ORG_NAME: Final[str] = "LabelForge"
ORG_DOMAIN: Final[str] = "labelforge.local"
APP_VERSION: Final[str] = "1.0.0"

#: The identity this application shipped under before it was renamed.
#: Settings are stored per (organisation, application), so these are needed to
#: migrate an existing installation's preferences, shortcuts, recent-project
#: list and stored API keys instead of silently starting from scratch.
# NOTE: these must keep the *previous* product name. A find-and-replace over
# the rename is exactly how they get clobbered, which silently turns the
# migration below into a no-op.
LEGACY_ORG_NAME: Final[str] = "VLMStudio"
LEGACY_APP_SHORT_NAME: Final[str] = "VLMStudio"

APP_TAGLINE: Final[str] = "Annotation workbench for vision-language datasets"

# ---------------------------------------------------------------------------
# Author / support
# ---------------------------------------------------------------------------
# Surfaced in the About box. Kept here so there is exactly one place to edit.

DEVELOPER_NAME: Final[str] = "Jarret Porter"
DEVELOPER_EMAIL: Final[str] = "jarretap0123@gmail.com"
DEVELOPER_TELEGRAM: Final[str] = "@blueW09"
DEVELOPER_WHATSAPP: Final[str] = "+15404436640"

#: Human-readable form of the WhatsApp number; links use the raw digits.
DEVELOPER_WHATSAPP_DISPLAY: Final[str] = "+1 540 443 6640"

COPYRIGHT_YEAR: Final[str] = "2026"
COPYRIGHT: Final[str] = f"© {COPYRIGHT_YEAR} {DEVELOPER_NAME}. All rights reserved."

#: Bumped whenever the on-disk project format changes incompatibly.
PROJECT_FORMAT_VERSION: Final[int] = 1

#: Bumped whenever :class:`app.models.schema.DatasetSchema` changes shape.
SCHEMA_FORMAT_VERSION: Final[int] = 1

PROJECT_FILE_EXTENSION: Final[str] = ".lfproj"

#: Extensions written by earlier versions. Still opened, never written, so a
#: project made before the rename is not stranded.
LEGACY_PROJECT_EXTENSIONS: Final[tuple[str, ...]] = (".vdsproj",)

#: Every extension the open dialog and the importer will accept.
PROJECT_EXTENSIONS: Final[tuple[str, ...]] = (
    PROJECT_FILE_EXTENSION,
    *LEGACY_PROJECT_EXTENSIONS,
)

PROJECT_FILE_FILTER: Final[str] = (
    "LabelForge Project (" + " ".join(f"*{e}" for e in PROJECT_EXTENSIONS) + ")"
    f";;LabelForge Project (*{PROJECT_FILE_EXTENSION})"
    ";;All files (*)"
)

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

#: Image extensions the importer accepts (lower-case, dot prefixed).
SUPPORTED_IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)

SUPPORTED_ANNOTATION_EXTENSIONS: Final[frozenset[str]] = frozenset({".json", ".jsonl"})

IMAGE_FILE_FILTER: Final[str] = (
    "Images (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff);;All files (*)"
)
JSON_FILE_FILTER: Final[str] = "JSON files (*.json);;JSON Lines (*.jsonl);;All files (*)"

#: Bytes read per chunk when hashing an image.
HASH_CHUNK_SIZE: Final[int] = 1024 * 1024

# ---------------------------------------------------------------------------
# Reserved keys inside a serialised annotation record
# ---------------------------------------------------------------------------

#: Key holding the canonical bounding box.
BBOX_KEY: Final[str] = "bbox"

#: Key holding provenance / review bookkeeping written by this application.
METADATA_KEY: Final[str] = "_metadata"

#: Key holding the stable annotation identifier.
ANNOTATION_ID_KEY: Final[str] = "_id"

#: Keys that are never treated as user-editable schema fields.
RESERVED_ANNOTATION_KEYS: Final[frozenset[str]] = frozenset(
    {BBOX_KEY, METADATA_KEY, ANNOTATION_ID_KEY}
)

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class FieldType(str, Enum):
    """Types a dynamic dataset field may take."""

    STRING = "string"
    MULTILINE_TEXT = "multiline_text"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    ENUM = "enum"
    LIST = "list"
    OBJECT = "object"
    BBOX = "bbox"

    @property
    def label(self) -> str:
        return _FIELD_TYPE_LABELS[self]

    @property
    def is_numeric(self) -> bool:
        return self in (FieldType.INTEGER, FieldType.FLOAT)

    @property
    def is_container(self) -> bool:
        return self in (FieldType.LIST, FieldType.OBJECT)

    @property
    def is_textual(self) -> bool:
        return self in (FieldType.STRING, FieldType.MULTILINE_TEXT)


_FIELD_TYPE_LABELS: Final[dict[FieldType, str]] = {
    FieldType.STRING: "Text",
    FieldType.MULTILINE_TEXT: "Long text",
    FieldType.INTEGER: "Integer",
    FieldType.FLOAT: "Decimal",
    FieldType.BOOLEAN: "Boolean",
    FieldType.ENUM: "Choice",
    FieldType.LIST: "List",
    FieldType.OBJECT: "Object",
    FieldType.BBOX: "Bounding box",
}


class ReviewState(str, Enum):
    """Human-review lifecycle for an image or a single annotation."""

    UNREVIEWED = "unreviewed"
    AI_SUGGESTED = "ai_suggested"
    HUMAN_EDITED = "human_edited"
    REVIEWED = "reviewed"
    APPROVED = "approved"
    REJECTED = "rejected"

    @property
    def label(self) -> str:
        return _REVIEW_STATE_LABELS[self]

    @property
    def is_settled(self) -> bool:
        """True when a human has explicitly signed off on the item."""
        return self in (ReviewState.APPROVED, ReviewState.REJECTED, ReviewState.REVIEWED)


_REVIEW_STATE_LABELS: Final[dict[ReviewState, str]] = {
    ReviewState.UNREVIEWED: "Unreviewed",
    ReviewState.AI_SUGGESTED: "AI Suggested",
    ReviewState.HUMAN_EDITED: "Human Edited",
    ReviewState.REVIEWED: "Reviewed",
    ReviewState.APPROVED: "Approved",
    ReviewState.REJECTED: "Rejected",
}


class AuthorKind(str, Enum):
    """Who produced (or last touched) a piece of annotation data."""

    HUMAN = "human"
    AI = "ai"
    AI_THEN_HUMAN = "ai_then_human"
    IMPORT = "import"

    @property
    def label(self) -> str:
        return _AUTHOR_KIND_LABELS[self]


_AUTHOR_KIND_LABELS: Final[dict[AuthorKind, str]] = {
    AuthorKind.HUMAN: "Human",
    AuthorKind.AI: "AI",
    AuthorKind.AI_THEN_HUMAN: "AI then human",
    AuthorKind.IMPORT: "Imported",
}


class ImageStatus(str, Enum):
    """Derived lifecycle state used for browser badges and filtering."""

    UNANNOTATED = "unannotated"
    ANNOTATED = "annotated"
    MODIFIED = "modified"
    VALIDATED = "validated"
    NEEDS_REVIEW = "needs_review"
    AI_GENERATED = "ai_generated"
    ERROR = "error"

    @property
    def label(self) -> str:
        return _IMAGE_STATUS_LABELS[self]


_IMAGE_STATUS_LABELS: Final[dict[ImageStatus, str]] = {
    ImageStatus.UNANNOTATED: "Unannotated",
    ImageStatus.ANNOTATED: "Annotated",
    ImageStatus.MODIFIED: "Modified",
    ImageStatus.VALIDATED: "Validated",
    ImageStatus.NEEDS_REVIEW: "Needs Review",
    ImageStatus.AI_GENERATED: "AI Generated",
    ImageStatus.ERROR: "Error",
}


class BrowserFilter(str, Enum):
    """Filter presets offered by the dataset browser."""

    ALL = "all"
    ANNOTATED = "annotated"
    UNANNOTATED = "unannotated"
    MODIFIED = "modified"
    VALIDATED = "validated"
    NEEDS_REVIEW = "needs_review"
    AI_GENERATED = "ai_generated"
    ERRORS = "errors"

    @property
    def label(self) -> str:
        return _BROWSER_FILTER_LABELS[self]


_BROWSER_FILTER_LABELS: Final[dict[BrowserFilter, str]] = {
    BrowserFilter.ALL: "All",
    BrowserFilter.ANNOTATED: "Annotated",
    BrowserFilter.UNANNOTATED: "Unannotated",
    BrowserFilter.MODIFIED: "Modified",
    BrowserFilter.VALIDATED: "Validated",
    BrowserFilter.NEEDS_REVIEW: "Needs Review",
    BrowserFilter.AI_GENERATED: "AI Generated",
    BrowserFilter.ERRORS: "Errors",
}


class Severity(str, Enum):
    """Severity of a validation issue."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    @property
    def label(self) -> str:
        return self.value.upper()

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK: Final[dict[Severity, int]] = {
    Severity.ERROR: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
}


class ExportFormat(str, Enum):
    """Supported dataset export layouts."""

    IMAGES_AND_JSON = "images_and_json"
    MANIFEST = "manifest"
    JSONL = "jsonl"
    VLM_CONVERSATION = "vlm_conversation"

    @property
    def label(self) -> str:
        return _EXPORT_FORMAT_LABELS[self]


_EXPORT_FORMAT_LABELS: Final[dict[ExportFormat, str]] = {
    ExportFormat.IMAGES_AND_JSON: "Images + individual JSON",
    ExportFormat.MANIFEST: "Combined manifest (dataset.json)",
    ExportFormat.JSONL: "JSON Lines (dataset.jsonl)",
    ExportFormat.VLM_CONVERSATION: "VLM conversation dataset",
}


class WorkspaceMode(str, Enum):
    """Primary workspace tabs."""

    ANNOTATE = "annotate"
    REVIEW = "review"
    DATASET = "dataset"

    @property
    def label(self) -> str:
        return self.value.capitalize()


class AnalysisMode(str, Enum):
    """Whether a model request included pixels or only text."""

    IMAGE_AND_TEXT = "image_and_text"
    TEXT_ONLY = "text_only"

    @property
    def label(self) -> str:
        return (
            "IMAGE + TEXT ANALYSIS"
            if self is AnalysisMode.IMAGE_AND_TEXT
            else "TEXT-ONLY ANALYSIS"
        )


class PromptKind(str, Enum):
    """Built-in prompt template slots."""

    FULL_IMAGE_ANALYSIS = "full_image_analysis"
    SELECTED_OBJECT_ANALYSIS = "selected_object_analysis"
    METADATA_COMPLETION = "metadata_completion"
    REASONING_IMPROVEMENT = "reasoning_improvement"
    CONSISTENCY_CHECK = "consistency_check"
    CUSTOM = "custom"

    @property
    def label(self) -> str:
        return _PROMPT_KIND_LABELS[self]


_PROMPT_KIND_LABELS: Final[dict[PromptKind, str]] = {
    PromptKind.FULL_IMAGE_ANALYSIS: "Full Image Analysis",
    PromptKind.SELECTED_OBJECT_ANALYSIS: "Selected Object Analysis",
    PromptKind.METADATA_COMPLETION: "Metadata Completion",
    PromptKind.REASONING_IMPROVEMENT: "Reasoning Improvement",
    PromptKind.CONSISTENCY_CHECK: "Consistency Check",
    PromptKind.CUSTOM: "Custom",
}


class ApiType(str, Enum):
    """Inference transport dialects."""

    OPENAI_COMPATIBLE = "openai_compatible"

    @property
    def label(self) -> str:
        return "OpenAI-Compatible (llama.cpp / vLLM / Ollama)"


class CapabilityState(str, Enum):
    """Tri-state result of a capability probe."""

    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"

    @property
    def symbol(self) -> str:
        return {"yes": "✓", "no": "✕", "unknown": "?"}[self.value]

    @property
    def label(self) -> str:
        return {"yes": "Supported", "no": "Unavailable", "unknown": "Unknown"}[self.value]


class ThemeMode(str, Enum):
    DARK = "dark"
    LIGHT = "light"

    @property
    def label(self) -> str:
        return self.value.capitalize()


class WidgetStyle(str, Enum):
    """How a field should be *presented*, independently of its type.

    A ``enum`` field holds the same data whether it is drawn as a drop-down, a
    radio group or a segmented button row -- which one reads best depends on
    how many choices there are and how often the annotator switches between
    them. Keeping presentation separate from type means changing the look never
    risks the data.

    ``AUTO`` lets the field type pick a sensible default.
    """

    AUTO = "auto"

    # enum
    DROPDOWN = "dropdown"
    RADIO = "radio"
    SEGMENTED = "segmented"

    # boolean
    CHECKBOX = "checkbox"
    TOGGLE_BUTTONS = "toggle_buttons"

    # string
    LINE = "line"
    MULTILINE = "multiline"

    # numeric
    SPINBOX = "spinbox"
    SLIDER = "slider"

    # list
    COMMA_LIST = "comma_list"
    TAGS = "tags"

    # object
    KEY_VALUE_TABLE = "key_value_table"
    SUB_FIELDS = "sub_fields"

    @property
    def label(self) -> str:
        return _WIDGET_STYLE_LABELS[self]

    @property
    def hint(self) -> str:
        return _WIDGET_STYLE_HINTS[self]

    @classmethod
    def for_type(cls, field_type: "FieldType") -> tuple["WidgetStyle", ...]:
        """The styles that are meaningful for ``field_type``."""
        return _WIDGET_STYLES_BY_TYPE.get(field_type, (cls.AUTO,))


_WIDGET_STYLE_LABELS: Final[dict[WidgetStyle, str]] = {
    WidgetStyle.AUTO: "Automatic",
    WidgetStyle.DROPDOWN: "Drop-down",
    WidgetStyle.RADIO: "Radio buttons",
    WidgetStyle.SEGMENTED: "Segmented buttons",
    WidgetStyle.CHECKBOX: "Check box",
    WidgetStyle.TOGGLE_BUTTONS: "Yes / No buttons",
    WidgetStyle.LINE: "Single-line text",
    WidgetStyle.MULTILINE: "Multi-line text",
    WidgetStyle.SPINBOX: "Number box",
    WidgetStyle.SLIDER: "Slider",
    WidgetStyle.COMMA_LIST: "Comma-separated",
    WidgetStyle.TAGS: "Tag chips",
    WidgetStyle.KEY_VALUE_TABLE: "Key / value table",
    WidgetStyle.SUB_FIELDS: "Sub-fields",
}

_WIDGET_STYLE_HINTS: Final[dict[WidgetStyle, str]] = {
    WidgetStyle.AUTO: "Let the field type choose.",
    WidgetStyle.DROPDOWN: "Compact; best when there are many choices.",
    WidgetStyle.RADIO: "All choices visible at once; best for 2-6 options.",
    WidgetStyle.SEGMENTED: "A single row of buttons; best for 2-4 short options.",
    WidgetStyle.CHECKBOX: "A single tick box.",
    WidgetStyle.TOGGLE_BUTTONS: "Two buttons, so the current value is unmistakable.",
    WidgetStyle.LINE: "One line of text.",
    WidgetStyle.MULTILINE: "A resizable paragraph box with a word count.",
    WidgetStyle.SPINBOX: "Type or step a number.",
    WidgetStyle.SLIDER: "Drag a value between the minimum and maximum.",
    WidgetStyle.COMMA_LIST: "Type values separated by commas.",
    WidgetStyle.TAGS: "Add and remove values as individual chips.",
    WidgetStyle.KEY_VALUE_TABLE: "Free-form keys the annotator can add and rename.",
    WidgetStyle.SUB_FIELDS: "A fixed set of named sub-fields, each with its own type.",
}

_WIDGET_STYLES_BY_TYPE: Final[dict["FieldType", tuple[WidgetStyle, ...]]] = {
    FieldType.ENUM: (
        WidgetStyle.AUTO,
        WidgetStyle.DROPDOWN,
        WidgetStyle.RADIO,
        WidgetStyle.SEGMENTED,
    ),
    FieldType.BOOLEAN: (
        WidgetStyle.AUTO,
        WidgetStyle.CHECKBOX,
        WidgetStyle.TOGGLE_BUTTONS,
    ),
    FieldType.STRING: (WidgetStyle.AUTO, WidgetStyle.LINE, WidgetStyle.MULTILINE),
    FieldType.MULTILINE_TEXT: (
        WidgetStyle.AUTO,
        WidgetStyle.MULTILINE,
        WidgetStyle.LINE,
    ),
    FieldType.INTEGER: (WidgetStyle.AUTO, WidgetStyle.SPINBOX, WidgetStyle.SLIDER),
    FieldType.FLOAT: (WidgetStyle.AUTO, WidgetStyle.SPINBOX, WidgetStyle.SLIDER),
    FieldType.LIST: (WidgetStyle.AUTO, WidgetStyle.TAGS, WidgetStyle.COMMA_LIST),
    FieldType.OBJECT: (
        WidgetStyle.AUTO,
        WidgetStyle.KEY_VALUE_TABLE,
        WidgetStyle.SUB_FIELDS,
    ),
    FieldType.BBOX: (WidgetStyle.AUTO,),
}


class CanvasTool(str, Enum):
    """Active pointer tool on the image canvas."""

    SELECT = "select"
    CREATE_BOX = "create_box"
    PAN = "pan"

    @property
    def label(self) -> str:
        return {"select": "Select", "create_box": "Draw Box", "pan": "Pan"}[self.value]


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_AUTOSAVE_INTERVAL_SECONDS: Final[int] = 30
MIN_AUTOSAVE_INTERVAL_SECONDS: Final[int] = 5
MAX_AUTOSAVE_INTERVAL_SECONDS: Final[int] = 3600

DEFAULT_MODEL_TIMEOUT_SECONDS: Final[float] = 120.0
DEFAULT_MODEL_TEMPERATURE: Final[float] = 0.2
DEFAULT_MODEL_MAX_TOKENS: Final[int] = 2048
DEFAULT_BATCH_CONCURRENCY: Final[int] = 1
MAX_BATCH_CONCURRENCY: Final[int] = 8

#: Example preset created on first run. Fully editable and persisted.
EXAMPLE_MODEL_NAME: Final[str] = "Local Qwen"
EXAMPLE_MODEL_BASE_URL: Final[str] = "http://192.168.130.162:8080"

THUMBNAIL_SIZE: Final[int] = 96
THUMBNAIL_CACHE_LIMIT: Final[int] = 2048
PIXMAP_CACHE_KB: Final[int] = 256 * 1024

MIN_BBOX_SIZE: Final[float] = 1.0
BBOX_HANDLE_SIZE: Final[float] = 8.0

ZOOM_MIN: Final[float] = 0.02
ZOOM_MAX: Final[float] = 64.0
ZOOM_STEP: Final[float] = 1.15

#: Strings longer than this are inferred as ``multiline_text``.
MULTILINE_INFERENCE_THRESHOLD: Final[int] = 120

#: A string field with at most this many distinct values becomes an enum candidate.
ENUM_INFERENCE_MAX_CARDINALITY: Final[int] = 12

MAX_RECENT_PROJECTS: Final[int] = 12
MAX_AI_HISTORY_ENTRIES: Final[int] = 500
MAX_UNDO_STEPS: Final[int] = 200

LOG_FILE_NAME: Final[str] = "app.log"
LOG_MAX_BYTES: Final[int] = 2 * 1024 * 1024
LOG_BACKUP_COUNT: Final[int] = 5

#: Palette used to colour bounding boxes by label (index = stable hash of label).
BBOX_PALETTE: Final[tuple[str, ...]] = (
    "#4FC3F7",
    "#81C784",
    "#FFB74D",
    "#E57373",
    "#BA68C8",
    "#4DD0E1",
    "#FFD54F",
    "#A1887F",
    "#F06292",
    "#9575CD",
    "#AED581",
    "#64B5F6",
)
