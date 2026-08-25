"""Dynamic dataset schema.

Nothing in this application hard-codes ``label``/``authenticity``/``status``.
A :class:`DatasetSchema` is data: it is created by the user, inferred from an
import, stored in the project file, rendered by the inspector, and used to
build model prompts.

The schema is *descriptive, not restrictive*: an annotation may carry fields the
schema has never heard of, and those fields are always preserved.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.constants import (
    ENUM_INFERENCE_MAX_CARDINALITY,
    MULTILINE_INFERENCE_THRESHOLD,
    RESERVED_ANNOTATION_KEYS,
    SCHEMA_FORMAT_VERSION,
    FieldType,
    WidgetStyle,
)

__all__ = [
    "FieldDefinition",
    "DatasetSchema",
    "SchemaChangeImpact",
    "infer_field_type",
    "infer_schema_from_records",
    "default_schema",
    "is_valid_field_name",
]

#: Field names must be JSON-friendly identifiers.
_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


def is_valid_field_name(name: str) -> bool:
    """True when ``name`` is usable as a schema field name."""
    return bool(name) and bool(_FIELD_NAME_RE.match(name)) and name not in RESERVED_ANNOTATION_KEYS


# ---------------------------------------------------------------------------
# Field definition
# ---------------------------------------------------------------------------


class FieldDefinition(BaseModel):
    """One user-defined field in the dataset schema."""

    model_config = ConfigDict(validate_assignment=True)

    name: str
    type: FieldType = FieldType.STRING
    required: bool = False
    options: list[str] = Field(default_factory=list)
    default: Any = None
    description: str = ""

    #: Show in the on-canvas badge next to the bounding box.
    show_in_badge: bool = False

    #: Minimum / maximum for numeric fields (``None`` means unbounded).
    minimum: float | None = None
    maximum: float | None = None

    #: For ``object`` fields: describes the expected value type of each key,
    #: which drives the checklist/scores table editors.
    value_type: FieldType | None = None

    #: For ``object`` fields with a *fixed* shape: named sub-fields, each with
    #: its own type and widget. Leave empty for the free-form key/value table
    #: that arbitrary score sets need.
    children: list["FieldDefinition"] = Field(default_factory=list)

    #: How the field is drawn. Presentation only -- changing it never changes
    #: the stored value, so a choice list can move between a drop-down and
    #: radio buttons freely.
    widget: WidgetStyle = WidgetStyle.AUTO

    #: Collapsed in the inspector by default (useful for long text blocks).
    collapsed: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field name must not be empty")
        if value in RESERVED_ANNOTATION_KEYS:
            raise ValueError(f"'{value}' is reserved by the application")
        if not _FIELD_NAME_RE.match(value):
            raise ValueError(
                "field name must start with a letter or underscore and contain "
                "only letters, digits, underscores or hyphens"
            )
        return value

    @field_validator("options")
    @classmethod
    def _dedupe_options(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in values:
            text = str(item)
            if text not in seen:
                seen.add(text)
                out.append(text)
        return out

    @model_validator(mode="after")
    def _check_consistency(self) -> "FieldDefinition":
        if self.type is FieldType.ENUM and not self.options:
            # An empty choice list is legal while the user is still editing;
            # validation of *annotations* against it simply cannot fail.
            pass
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError("minimum must not exceed maximum")
        return self

    # -- defaults -----------------------------------------------------------

    def default_value(self) -> Any:
        """A sensible starting value for a newly created annotation."""
        if self.default is not None:
            return _clone(self.default)
        match self.type:
            case FieldType.STRING | FieldType.MULTILINE_TEXT:
                return ""
            case FieldType.INTEGER:
                return 0
            case FieldType.FLOAT:
                return 0.0
            case FieldType.BOOLEAN:
                return False
            case FieldType.ENUM:
                return self.options[0] if self.options else ""
            case FieldType.LIST:
                return []
            case FieldType.OBJECT:
                # A fixed-shape object starts with every sub-field present, so
                # the annotator sees the form rather than an empty table.
                return {c.name: c.default_value() for c in self.children}
            case FieldType.BBOX:
                return None
        return None

    # -- coercion / validation ---------------------------------------------

    def coerce(self, value: Any) -> Any:
        """Best-effort conversion of ``value`` into this field's type.

        Raises:
            ValueError: when the value cannot be represented at all.
        """
        if value is None:
            return None
        match self.type:
            case FieldType.STRING | FieldType.MULTILINE_TEXT:
                if isinstance(value, (dict, list)):
                    raise ValueError("expected text, got a structured value")
                return str(value)
            case FieldType.INTEGER:
                if isinstance(value, bool):
                    return int(value)
                if isinstance(value, str) and not value.strip():
                    return None
                return int(round(float(value)))
            case FieldType.FLOAT:
                if isinstance(value, bool):
                    return float(value)
                if isinstance(value, str) and not value.strip():
                    return None
                return float(value)
            case FieldType.BOOLEAN:
                if isinstance(value, str):
                    lowered = value.strip().lower()
                    if lowered in ("true", "yes", "1", "on"):
                        return True
                    if lowered in ("false", "no", "0", "off", ""):
                        return False
                    raise ValueError(f"cannot read {value!r} as a boolean")
                return bool(value)
            case FieldType.ENUM:
                return str(value)
            case FieldType.LIST:
                if isinstance(value, list):
                    return list(value)
                if isinstance(value, tuple):
                    return list(value)
                if isinstance(value, str):
                    text = value.strip()
                    if not text:
                        return []
                    return [part.strip() for part in text.split(",") if part.strip()]
                raise ValueError("expected a list")
            case FieldType.OBJECT:
                if isinstance(value, dict):
                    return dict(value)
                raise ValueError("expected an object")
            case FieldType.BBOX:
                return value
        return value

    def issues_for(self, value: Any) -> list[str]:
        """Human-readable problems with ``value`` under this definition."""
        problems: list[str] = []
        missing = value is None or (isinstance(value, str) and not value.strip())
        if self.required and missing:
            problems.append(f"required field '{self.name}' is empty")
            return problems
        if missing:
            return problems

        match self.type:
            case FieldType.ENUM:
                if self.options and str(value) not in self.options:
                    allowed = ", ".join(self.options)
                    problems.append(
                        f"'{self.name}' value {value!r} is not one of: {allowed}"
                    )
            case FieldType.INTEGER:
                if isinstance(value, bool) or not isinstance(value, int):
                    if not (isinstance(value, float) and float(value).is_integer()):
                        problems.append(f"'{self.name}' should be an integer")
            case FieldType.FLOAT:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    problems.append(f"'{self.name}' should be a number")
            case FieldType.BOOLEAN:
                if not isinstance(value, bool):
                    problems.append(f"'{self.name}' should be true or false")
            case FieldType.LIST:
                if not isinstance(value, list):
                    problems.append(f"'{self.name}' should be a list")
            case FieldType.OBJECT:
                if not isinstance(value, dict):
                    problems.append(f"'{self.name}' should be an object")
            case FieldType.STRING | FieldType.MULTILINE_TEXT:
                if isinstance(value, (dict, list)):
                    problems.append(f"'{self.name}' should be text")

        if self.type.is_numeric and isinstance(value, (int, float)) and not isinstance(value, bool):
            if self.minimum is not None and value < self.minimum:
                problems.append(f"'{self.name}' is below the minimum of {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                problems.append(f"'{self.name}' is above the maximum of {self.maximum}")
        return problems

    def resolved_widget(self) -> WidgetStyle:
        """The concrete style to draw, resolving ``AUTO`` against the type."""
        if self.widget is not WidgetStyle.AUTO:
            allowed = WidgetStyle.for_type(self.type)
            if self.widget in allowed:
                return self.widget
        match self.type:
            case FieldType.ENUM:
                # A drop-down stays the default so that adding widget styles
                # did not silently restyle every existing project. Radio and
                # segmented are one click away per field.
                return WidgetStyle.DROPDOWN
            case FieldType.BOOLEAN:
                return WidgetStyle.CHECKBOX
            case FieldType.MULTILINE_TEXT:
                return WidgetStyle.MULTILINE
            case FieldType.STRING:
                return WidgetStyle.LINE
            case FieldType.INTEGER | FieldType.FLOAT:
                bounded = self.minimum is not None and self.maximum is not None
                return WidgetStyle.SLIDER if bounded else WidgetStyle.SPINBOX
            case FieldType.LIST:
                return WidgetStyle.TAGS
            case FieldType.OBJECT:
                return (
                    WidgetStyle.SUB_FIELDS if self.children else WidgetStyle.KEY_VALUE_TABLE
                )
        return WidgetStyle.AUTO

    def child(self, name: str) -> "FieldDefinition | None":
        for candidate in self.children:
            if candidate.name == name:
                return candidate
        return None

    @property
    def has_sub_fields(self) -> bool:
        return self.type is FieldType.OBJECT and bool(self.children)

    def json_type_hint(self) -> str:
        """Type description used when describing the schema to a model."""
        match self.type:
            case FieldType.STRING:
                return "string"
            case FieldType.MULTILINE_TEXT:
                return "string (may be several sentences)"
            case FieldType.INTEGER:
                return "integer"
            case FieldType.FLOAT:
                return "number"
            case FieldType.BOOLEAN:
                return "boolean"
            case FieldType.ENUM:
                allowed = ", ".join(f'"{o}"' for o in self.options)
                return f"string, one of [{allowed}]" if self.options else "string"
            case FieldType.LIST:
                return "array"
            case FieldType.OBJECT:
                if self.children:
                    inner = ", ".join(
                        f'"{c.name}": {c.json_type_hint()}' for c in self.children
                    )
                    return "object {" + inner + "}"
                inner_type = self.value_type.value if self.value_type else "any"
                return f"object with {inner_type} values"
            case FieldType.BBOX:
                return "array of 4 numbers [x1, y1, x2, y2] in pixels"
        return "any"


# ---------------------------------------------------------------------------
# Schema change impact
# ---------------------------------------------------------------------------


class SchemaChangeImpact(BaseModel):
    """Result of a dry-run for a destructive schema edit.

    Shown to the user before a field is deleted, renamed or retyped so that
    data is never silently discarded.
    """

    field_name: str
    operation: str
    affected_annotations: int = 0
    affected_images: int = 0
    sample_values: list[str] = Field(default_factory=list)
    data_loss: bool = False

    @property
    def is_destructive(self) -> bool:
        return self.data_loss and self.affected_annotations > 0

    def describe(self) -> str:
        if self.affected_annotations == 0:
            return f"No existing annotation uses '{self.field_name}'."
        noun = "annotation" if self.affected_annotations == 1 else "annotations"
        img = "image" if self.affected_images == 1 else "images"
        return (
            f"{self.operation} '{self.field_name}' affects "
            f"{self.affected_annotations} {noun} across {self.affected_images} {img}."
        )


# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------


class DatasetSchema(BaseModel):
    """An ordered collection of :class:`FieldDefinition` objects."""

    model_config = ConfigDict(validate_assignment=True)

    version: int = SCHEMA_FORMAT_VERSION
    name: str = "Default schema"
    fields: list[FieldDefinition] = Field(default_factory=list)

    #: Field consulted for the primary label (badges, statistics, colouring).
    label_field: str = "label"

    #: Image-level (not per-object) fields, e.g. scene notes.
    image_fields: list[FieldDefinition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _dedupe_fields(self) -> "DatasetSchema":
        seen: set[str] = set()
        unique: list[FieldDefinition] = []
        for field in self.fields:
            if field.name in seen:
                continue
            seen.add(field.name)
            unique.append(field)
        if len(unique) != len(self.fields):
            object.__setattr__(self, "fields", unique)
        return self

    # -- lookup -------------------------------------------------------------

    @property
    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]

    def get(self, name: str) -> FieldDefinition | None:
        for field in self.fields:
            if field.name == name:
                return field
        return None

    def index_of(self, name: str) -> int:
        for i, field in enumerate(self.fields):
            if field.name == name:
                return i
        return -1

    def has(self, name: str) -> bool:
        return self.get(name) is not None

    def get_image_field(self, name: str) -> FieldDefinition | None:
        for field in self.image_fields:
            if field.name == name:
                return field
        return None

    def badge_fields(self) -> list[str]:
        """Fields flagged for display on the canvas badge."""
        names = [f.name for f in self.fields if f.show_in_badge]
        if not names and self.has(self.label_field):
            names = [self.label_field]
        return names

    def enum_options(self, name: str) -> list[str]:
        field = self.get(name)
        return list(field.options) if field and field.type is FieldType.ENUM else []

    # -- mutation -----------------------------------------------------------

    def add_field(self, field: FieldDefinition, index: int | None = None) -> None:
        """Insert a field. Raises ValueError on a duplicate name."""
        if self.has(field.name):
            raise ValueError(f"a field named '{field.name}' already exists")
        fields = list(self.fields)
        if index is None or index >= len(fields):
            fields.append(field)
        else:
            fields.insert(max(0, index), field)
        self.fields = fields

    def remove_field(self, name: str) -> bool:
        remaining = [f for f in self.fields if f.name != name]
        if len(remaining) == len(self.fields):
            return False
        self.fields = remaining
        return True

    def rename_field(self, old_name: str, new_name: str) -> bool:
        """Rename in place, preserving order. Returns False if not found."""
        if old_name == new_name:
            return True
        if self.has(new_name):
            raise ValueError(f"a field named '{new_name}' already exists")
        fields = list(self.fields)
        for i, field in enumerate(fields):
            if field.name == old_name:
                updated = field.model_copy(deep=True)
                updated.name = new_name
                fields[i] = updated
                self.fields = fields
                if self.label_field == old_name:
                    self.label_field = new_name
                return True
        return False

    def replace_field(self, name: str, field: FieldDefinition) -> bool:
        fields = list(self.fields)
        for i, existing in enumerate(fields):
            if existing.name == name:
                fields[i] = field
                self.fields = fields
                if self.label_field == name and field.name != name:
                    self.label_field = field.name
                return True
        return False

    def move_field(self, name: str, new_index: int) -> bool:
        index = self.index_of(name)
        if index < 0:
            return False
        fields = list(self.fields)
        field = fields.pop(index)
        fields.insert(max(0, min(new_index, len(fields))), field)
        self.fields = fields
        return True

    # -- annotation helpers -------------------------------------------------

    def build_default_fields(self) -> dict[str, Any]:
        """Field dictionary for a freshly created annotation."""
        values: dict[str, Any] = {}
        for field in self.fields:
            if field.type is FieldType.BBOX:
                continue
            values[field.name] = field.default_value()
        return values

    def unknown_field_names(self, record_keys: Iterable[str]) -> list[str]:
        """Keys present in a record but absent from the schema."""
        known = set(self.field_names) | set(RESERVED_ANNOTATION_KEYS)
        return [key for key in record_keys if key not in known]

    def describe_for_prompt(self, *, indent: int = 2) -> str:
        """A compact, model-friendly description of the expected JSON object."""
        pad = " " * indent
        lines = ["{", f'{pad}"bbox": array of 4 numbers [x1, y1, x2, y2] in pixels,']
        for field in self.fields:
            if field.type is FieldType.BBOX:
                continue
            requirement = "required" if field.required else "optional"
            description = f" // {field.description}" if field.description else ""
            lines.append(
                f'{pad}"{field.name}": {field.json_type_hint()} ({requirement}){description},'
            )
        if len(lines) > 1:
            lines[-1] = lines[-1].rstrip(",")
        lines.append("}")
        return "\n".join(lines)

    def to_json_schema(self) -> dict[str, Any]:
        """A JSON Schema for one annotation object.

        Used for schema-constrained generation on servers that support it, and
        as documentation for those that do not.
        """
        properties: dict[str, Any] = {
            "bbox": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "[x1, y1, x2, y2] in original image pixels",
            }
        }
        required: list[str] = []
        for field in self.fields:
            if field.type is FieldType.BBOX:
                continue
            node: dict[str, Any] = {}
            match field.type:
                case FieldType.STRING | FieldType.MULTILINE_TEXT:
                    node["type"] = "string"
                case FieldType.INTEGER:
                    node["type"] = "integer"
                case FieldType.FLOAT:
                    node["type"] = "number"
                case FieldType.BOOLEAN:
                    node["type"] = "boolean"
                case FieldType.ENUM:
                    node["type"] = "string"
                    if field.options:
                        node["enum"] = list(field.options)
                case FieldType.LIST:
                    node["type"] = "array"
                case FieldType.OBJECT:
                    node["type"] = "object"
            if field.description:
                node["description"] = field.description
            if field.type.is_numeric:
                if field.minimum is not None:
                    node["minimum"] = field.minimum
                if field.maximum is not None:
                    node["maximum"] = field.maximum
            properties[field.name] = node
            if field.required:
                required.append(field.name)
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema

    def response_json_schema(self) -> dict[str, Any]:
        """JSON Schema for a full model response: ``{"objects": [...]}``."""
        return {
            "type": "object",
            "properties": {"objects": {"type": "array", "items": self.to_json_schema()}},
            "required": ["objects"],
        }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def infer_field_type(values: Sequence[Any], *, key: str = "") -> tuple[FieldType, list[str]]:
    """Infer a field type from observed values.

    Returns:
        A ``(type, enum_options)`` tuple. ``enum_options`` is empty unless the
        values look like a small closed vocabulary.
    """
    present = [v for v in values if v is not None]
    if not present:
        return FieldType.STRING, []

    if key.lower() in ("bbox", "box", "bounding_box") and all(
        isinstance(v, (list, tuple)) and len(v) == 4 for v in present
    ):
        return FieldType.BBOX, []

    if all(isinstance(v, bool) for v in present):
        return FieldType.BOOLEAN, []

    if all(isinstance(v, dict) for v in present):
        return FieldType.OBJECT, []

    if all(isinstance(v, (list, tuple)) for v in present):
        if all(len(v) == 4 and all(isinstance(n, (int, float)) for n in v) for v in present):
            if "bbox" in key.lower() or "box" in key.lower():
                return FieldType.BBOX, []
        return FieldType.LIST, []

    numeric = [v for v in present if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(numeric) == len(present):
        if all(isinstance(v, int) for v in numeric):
            return FieldType.INTEGER, []
        return FieldType.FLOAT, []

    strings = [str(v) for v in present]
    longest = max(len(s) for s in strings)
    if longest > MULTILINE_INFERENCE_THRESHOLD or any("\n" in s for s in strings):
        return FieldType.MULTILINE_TEXT, []

    # Names that conventionally hold prose are never treated as a vocabulary,
    # even when a small sample happens to repeat the same sentence.
    if _looks_like_prose_name(key) or any(_looks_like_sentence(s) for s in strings):
        return FieldType.MULTILINE_TEXT if longest > 60 else FieldType.STRING, []

    distinct = sorted({s for s in strings if s})
    if 0 < len(distinct) <= ENUM_INFERENCE_MAX_CARDINALITY and len(present) >= 2:
        return FieldType.ENUM, distinct

    return FieldType.STRING, []


#: Field names that always hold free text rather than a closed vocabulary.
_PROSE_NAME_HINTS: frozenset[str] = frozenset(
    {
        "reasoning",
        "analysis",
        "description",
        "caption",
        "notes",
        "note",
        "comment",
        "comments",
        "text",
        "summary",
        "explanation",
        "rationale",
        "justification",
        "observation",
        "observations",
        "prompt",
        "answer",
        "question",
    }
)


def _looks_like_prose_name(key: str) -> bool:
    lowered = key.lower()
    return any(hint in lowered for hint in _PROSE_NAME_HINTS)


def _looks_like_sentence(value: str) -> bool:
    """Heuristic: sentence-ish text should not become a choice list."""
    text = value.strip()
    if not text:
        return False
    if len(text.split()) > 6:
        return True
    return text.endswith((".", "!", "?", "…")) and len(text.split()) > 1


def infer_schema_from_records(
    records: Iterable[dict[str, Any]],
    *,
    name: str = "Inferred schema",
    sample_limit: int = 2000,
) -> DatasetSchema:
    """Build a schema by observing annotation records.

    Field order follows first-appearance order so that an inferred inspector
    layout mirrors the source files.
    """
    observed: dict[str, list[Any]] = {}
    order: list[str] = []
    seen_count = 0

    for record in records:
        if not isinstance(record, dict):
            continue
        seen_count += 1
        if seen_count > sample_limit:
            break
        for key, value in record.items():
            if key in RESERVED_ANNOTATION_KEYS:
                continue
            if key not in observed:
                observed[key] = []
                order.append(key)
            observed[key].append(value)

    fields: list[FieldDefinition] = []
    for key in order:
        if not is_valid_field_name(key):
            # Preserve the data but do not create an un-nameable schema field.
            continue
        field_type, options = infer_field_type(observed[key], key=key)
        definition = FieldDefinition(name=key, type=field_type, options=options)
        if field_type is FieldType.OBJECT:
            nested_values = [
                inner
                for value in observed[key]
                if isinstance(value, dict)
                for inner in value.values()
            ]
            if nested_values:
                inner_type, _ = infer_field_type(nested_values)
                definition.value_type = inner_type
        fields.append(definition)

    label_field = "label" if any(f.name == "label" for f in fields) else (
        fields[0].name if fields else "label"
    )
    schema = DatasetSchema(name=name, fields=fields, label_field=label_field)
    for field in schema.fields:
        if field.name == schema.label_field:
            field.show_in_badge = True
    return schema


def default_schema() -> DatasetSchema:
    """The starter schema offered for a brand-new project.

    Every value here is a *suggestion*: the user can rename, retype or delete
    any of it from the Schema Manager.
    """
    fields = [
        FieldDefinition(
            name="label",
            type=FieldType.ENUM,
            required=True,
            options=["ObjectTypeA", "ObjectTypeB", "ObjectTypeC", "Unknown"],
            default="Unknown",
            description="Primary object class.",
            show_in_badge=True,
        ),
        FieldDefinition(
            name="authenticity",
            type=FieldType.ENUM,
            options=["Genuine", "Synthetic", "Uncertain"],
            default="Uncertain",
            description="Whether the object appears genuine or synthetic.",
            show_in_badge=True,
        ),
        FieldDefinition(
            name="status",
            type=FieldType.ENUM,
            options=["Exposed", "Occluded", "Camouflaged", "Unknown"],
            default="Unknown",
            description="Visibility of the object within the scene.",
        ),
        FieldDefinition(
            name="confidence",
            type=FieldType.ENUM,
            options=["High", "Medium", "Low", "Zero"],
            default="Medium",
            description="Annotator confidence in this record.",
            show_in_badge=True,
        ),
        FieldDefinition(
            name="analysis",
            type=FieldType.MULTILINE_TEXT,
            description="Free-form reasoning describing the object.",
        ),
        FieldDefinition(
            name="scores",
            type=FieldType.OBJECT,
            value_type=FieldType.FLOAT,
            description="Arbitrary named numeric scores.",
        ),
        FieldDefinition(
            name="checklist_reasoning",
            type=FieldType.OBJECT,
            value_type=FieldType.INTEGER,
            description="Per-question checklist results.",
        ),
        FieldDefinition(
            name="tags",
            type=FieldType.LIST,
            description="Free-form tags used for search and filtering.",
        ),
        FieldDefinition(
            name="notes",
            type=FieldType.MULTILINE_TEXT,
            description="Annotator notes; not intended for training text.",
        ),
    ]
    return DatasetSchema(name="Default schema", fields=fields, label_field="label")


def _clone(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    return value
