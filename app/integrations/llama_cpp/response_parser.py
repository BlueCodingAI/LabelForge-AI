"""Turn model output into annotations without ever trusting it.

A language model will happily return a bounding box outside the image, an enum
value with the wrong capitalisation, five numbers in a four-number box, JSON
wrapped in prose, or prose with no JSON at all. Every one of those is a
*warning attached to salvaged data*, never an exception and never a silent
correction: the human sees the warnings next to the suggestion diff and decides.

The one hard rule inherited from :mod:`app.models.annotation`: nothing the model
returned is discarded. Unknown keys survive as new fields, an unreadable box
survives in ``invalid_bbox_raw``, and a value that fails coercion is dropped
from that one field only - never from the whole object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

from app.constants import FieldType, ReviewState, Severity
from app.models.annotation import Annotation, BBox, Provenance
from app.models.schema import DatasetSchema, FieldDefinition
from app.utils.json_utils import JsonError, dumps, extract_json_object

__all__ = [
    "ParsedSuggestion",
    "parse_annotation_response",
    "parse_consistency_response",
    "parse_text_improvement",
]

#: Keys a model plausibly uses for "here is the list of objects". The first is
#: what every built-in template asks for; the rest are observed drift.
_LIST_KEYS: Final[tuple[str, ...]] = (
    "objects",
    "annotations",
    "results",
    "detections",
    "items",
    "data",
    "predictions",
    "boxes",
)

#: Severity synonyms seen in the wild, mapped onto the application's three.
_SEVERITY_ALIASES: Final[dict[str, Severity]] = {
    "error": Severity.ERROR,
    "errors": Severity.ERROR,
    "critical": Severity.ERROR,
    "fatal": Severity.ERROR,
    "high": Severity.ERROR,
    "major": Severity.ERROR,
    "contradiction": Severity.ERROR,
    "warning": Severity.WARNING,
    "warn": Severity.WARNING,
    "medium": Severity.WARNING,
    "moderate": Severity.WARNING,
    "minor": Severity.WARNING,
    "info": Severity.INFO,
    "information": Severity.INFO,
    "informational": Severity.INFO,
    "note": Severity.INFO,
    "notice": Severity.INFO,
    "low": Severity.INFO,
    "suggestion": Severity.INFO,
    "hint": Severity.INFO,
}

#: Longest raw value echoed back inside a warning message.
_VALUE_PREVIEW = 80


@dataclass(slots=True)
class ParsedSuggestion:
    """Result of reading one annotation response.

    ``ok`` means *the response was understood*, not *the response was useful*:
    a model that correctly reports an empty scene returns ``ok=True`` with no
    annotations, while unparsable output returns ``ok=False`` and the reason in
    :attr:`warnings`.
    """

    annotations: list[Annotation]
    warnings: list[str] = field(default_factory=list)
    raw: Any = None
    ok: bool = False


def parse_annotation_response(
    text: str,
    schema: DatasetSchema,
    *,
    image_width: int,
    image_height: int,
    model_name: str | None = None,
) -> ParsedSuggestion:
    """Parse a model answer into AI-suggested annotations.

    Accepts ``{"objects": [...]}`` (what the built-in prompts ask for), a bare
    array, a single object, or a one-key wrapper under another name. Boxes are
    clamped to the image, known fields are coerced to their schema type and enum
    values are matched case-insensitively; each repair adds a warning.

    Args:
        text: Raw ``message.content`` from the model.
        schema: Active dataset schema, used for coercion only - unknown keys are
            still kept.
        image_width: Image width in pixels; ``0`` disables clamping.
        image_height: Image height in pixels; ``0`` disables clamping.
        model_name: Stamped into provenance so the diff can say who suggested
            this.

    Never raises.
    """
    warnings: list[str] = []

    try:
        raw = extract_json_object(text)
    except JsonError as exc:
        return ParsedSuggestion(annotations=[], warnings=[str(exc)], raw=text, ok=False)
    except Exception as exc:  # noqa: BLE001 - a parser must not take the app down
        return ParsedSuggestion(
            annotations=[],
            warnings=[f"Could not read the model response: {exc}"],
            raw=text,
            ok=False,
        )

    entries, shape_warning = _extract_entries(raw)
    if shape_warning:
        warnings.append(shape_warning)
    if entries is None:
        return ParsedSuggestion(annotations=[], warnings=warnings, raw=raw, ok=False)

    annotations: list[Annotation] = []
    unknown_keys: list[str] = []

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            warnings.append(
                f"Object {index + 1} was {_type_name(entry)}, not a JSON object - skipped."
            )
            continue
        try:
            annotation = Annotation.from_record(entry)
        except Exception as exc:  # noqa: BLE001 - one bad object is not a failure
            warnings.append(f"Object {index + 1} could not be read ({exc}) - skipped.")
            continue

        _repair_bbox(annotation, index, image_width, image_height, warnings)
        _coerce_fields(annotation, index, schema, warnings, unknown_keys)

        annotation.provenance = Provenance.for_ai(model_name)
        annotation.review_state = ReviewState.AI_SUGGESTED
        annotations.append(annotation)

    if unknown_keys:
        warnings.append(
            f"Model returned {len(unknown_keys)} field(s) not in the schema "
            f"({', '.join(unknown_keys)}); kept as new fields."
        )
    if not annotations and not any(w.endswith("skipped.") for w in warnings):
        warnings.append("Model reported no objects.")

    return ParsedSuggestion(annotations=annotations, warnings=warnings, raw=raw, ok=True)


# ---------------------------------------------------------------------------
# Shape handling
# ---------------------------------------------------------------------------


def _extract_entries(raw: Any) -> tuple[list[Any] | None, str | None]:
    """Locate the list of object records inside whatever the model returned.

    Returns ``(entries, warning)``; ``entries`` is ``None`` only when the
    payload cannot be interpreted as objects at all.
    """
    if isinstance(raw, list):
        return raw, None

    if not isinstance(raw, dict):
        return None, (
            f"Model returned {_type_name(raw)} where a JSON object or array was expected."
        )

    for key in _LIST_KEYS:
        value = raw.get(key)
        if isinstance(value, list):
            note = (
                None
                if key == "objects"
                else f"Model used the key {key!r} instead of 'objects'."
            )
            return value, note
        if isinstance(value, dict):
            note = f"Model returned a single object under {key!r}."
            return [value], note

    # A one-key wrapper under an unexpected name, e.g. {"annotation_list": [...]}.
    if len(raw) == 1:
        only_key, only_value = next(iter(raw.items()))
        if isinstance(only_value, list):
            return only_value, f"Model used the key {only_key!r} instead of 'objects'."
        if isinstance(only_value, dict):
            return (
                [only_value],
                f"Model returned a single object under {only_key!r}.",
            )

    # A bare single object: the common shape when the prompt asked for one.
    return [raw], "Model returned a single object rather than an 'objects' array."


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__


# ---------------------------------------------------------------------------
# Repair passes
# ---------------------------------------------------------------------------


def _repair_bbox(
    annotation: Annotation,
    index: int,
    image_width: int,
    image_height: int,
    warnings: list[str],
) -> None:
    """Clamp the box into the image, warning about anything that had to move."""
    label = f"Object {index + 1}"

    if annotation.bbox is None:
        if annotation.invalid_bbox_raw is not None:
            warnings.append(
                f"{label}: bbox {_preview(annotation.invalid_bbox_raw)} is not four "
                f"numbers [x1, y1, x2, y2]; the raw value was kept for review."
            )
        return

    if image_width <= 0 or image_height <= 0:
        return

    original = annotation.bbox
    clamped = original.clamped(image_width, image_height)
    if not _same_box(original, clamped):
        warnings.append(
            f"{label}: bbox {original} fell outside the "
            f"{image_width}x{image_height} image and was clamped to {clamped}."
        )
        annotation.bbox = clamped

    if annotation.bbox.is_degenerate():
        warnings.append(
            f"{label}: bbox {annotation.bbox} is smaller than one pixel; "
            f"check it before accepting."
        )


def _same_box(a: BBox, b: BBox) -> bool:
    return all(abs(x - y) < 1e-6 for x, y in zip(a.to_list(), b.to_list()))


def _coerce_fields(
    annotation: Annotation,
    index: int,
    schema: DatasetSchema,
    warnings: list[str],
    unknown_keys: list[str],
) -> None:
    """Coerce known fields to their schema type; keep unknown ones untouched."""
    label = f"Object {index + 1}"

    for name in list(annotation.fields.keys()):
        definition = schema.get(name)
        if definition is None:
            if name not in unknown_keys:
                unknown_keys.append(name)
            continue

        value = annotation.fields[name]
        try:
            coerced = definition.coerce(value)
        except (ValueError, TypeError) as exc:
            warnings.append(
                f"{label}: '{name}' value {_preview(value)} is not a valid "
                f"{definition.type.label.lower()} ({exc}); the value was dropped."
            )
            annotation.fields.pop(name, None)
            continue

        if definition.type is FieldType.ENUM:
            coerced = _match_enum(label, definition, coerced, warnings)

        annotation.fields[name] = coerced


def _match_enum(
    label: str,
    definition: FieldDefinition,
    value: Any,
    warnings: list[str],
) -> Any:
    """Snap an enum value onto the schema's vocabulary when it is close enough.

    Models routinely answer ``"genuine"`` for ``"Genuine"`` or add stray
    whitespace/underscores. Those are normalised (with a note, because the value
    did change). Anything genuinely new is kept verbatim and reported, so the
    user can either fix the model output or extend the schema.
    """
    if not definition.options or value in (None, ""):
        return value

    text = str(value)
    if text in definition.options:
        return text

    normalised = _normalise_choice(text)
    for option in definition.options:
        if _normalise_choice(option) == normalised:
            warnings.append(
                f"{label}: '{definition.name}' value {text!r} was matched to "
                f"the schema option {option!r}."
            )
            return option

    allowed = ", ".join(definition.options)
    warnings.append(
        f"{label}: '{definition.name}' value {text!r} is not one of [{allowed}]; "
        f"kept as-is for review."
    )
    return text


def _normalise_choice(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _preview(value: Any) -> str:
    """Short, log-safe rendering of a raw model value."""
    if isinstance(value, str):
        rendered = repr(value)
    else:
        try:
            rendered = dumps(value, indent=None)
        except Exception:  # noqa: BLE001
            rendered = repr(value)
    rendered = rendered.replace("\n", " ")
    if len(rendered) > _VALUE_PREVIEW:
        rendered = rendered[: _VALUE_PREVIEW - 1] + "…"
    return rendered


# ---------------------------------------------------------------------------
# Consistency check
# ---------------------------------------------------------------------------


def parse_consistency_response(text: str) -> list[dict[str, Any]]:
    """Read the consistency template's ``{"issues": [...]}`` answer.

    Returns one dict per issue with the keys ``object_index`` (int),
    ``field`` (str), ``severity`` (:class:`Severity`) and ``message`` (str).
    Unreadable output yields a single INFO issue explaining that, rather than an
    exception: a failed audit must never block the user's editing session.
    """
    try:
        raw = extract_json_object(text)
    except Exception as exc:  # noqa: BLE001 - JsonError plus anything unforeseen
        stripped = (text or "").strip()
        if stripped:
            return [
                {
                    "object_index": -1,
                    "field": "",
                    "severity": Severity.INFO,
                    "message": stripped[:1000],
                }
            ]
        return [
            {
                "object_index": -1,
                "field": "",
                "severity": Severity.INFO,
                "message": f"Model returned no readable issues ({exc}).",
            }
        ]

    entries: list[Any]
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        found: list[Any] | None = None
        for key in ("issues", "problems", "findings", "errors", "results"):
            value = raw.get(key)
            if isinstance(value, list):
                found = value
                break
            if isinstance(value, dict):
                found = [value]
                break
        entries = found if found is not None else [raw]
    else:
        return []

    issues: list[dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, str):
            issues.append(
                {
                    "object_index": -1,
                    "field": "",
                    "severity": Severity.WARNING,
                    "message": entry.strip(),
                }
            )
            continue
        if not isinstance(entry, dict):
            continue
        message = _first_string(entry, ("message", "issue", "description", "detail", "text"))
        if not message:
            continue
        issues.append(
            {
                "object_index": _as_index(
                    entry.get("object_index", entry.get("index", entry.get("object")))
                ),
                "field": str(
                    _first_string(entry, ("field", "field_name", "key", "attribute")) or ""
                ),
                "severity": normalise_severity(entry.get("severity", entry.get("level"))),
                "message": message,
            }
        )
    return issues


def normalise_severity(value: Any) -> Severity:
    """Map any severity-ish string onto :class:`Severity` (default WARNING)."""
    if isinstance(value, Severity):
        return value
    if isinstance(value, str):
        return _SEVERITY_ALIASES.get(value.strip().lower(), Severity.WARNING)
    return Severity.WARNING


def _first_string(entry: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _as_index(value: Any) -> int:
    """Object index, or ``-1`` when the model did not give a usable one."""
    if isinstance(value, bool):
        return -1
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return -1
    return -1


# ---------------------------------------------------------------------------
# Text-only helpers
# ---------------------------------------------------------------------------


def parse_text_improvement(text: str, fallback_field: str) -> dict[str, str]:
    """Read a rewrite/expand helper's answer as ``{field: new_text}``.

    These prompts ask for JSON but frequently get prose back, because the task
    itself is prose. That is treated as success: the whole response becomes the
    value of ``fallback_field``. An empty response yields an empty dict so the
    caller can report "the model returned nothing" instead of blanking a field.
    """
    stripped = (text or "").strip()
    if not stripped:
        return {}

    try:
        raw = extract_json_object(stripped)
    except Exception:  # noqa: BLE001 - prose is an expected answer here
        return {fallback_field: stripped}

    if isinstance(raw, str):
        return {fallback_field: raw.strip()} if raw.strip() else {}
    if isinstance(raw, (int, float, bool)):
        return {fallback_field: str(raw)}

    if isinstance(raw, list):
        first_dict = next((item for item in raw if isinstance(item, dict)), None)
        if first_dict is None:
            return {fallback_field: stripped}
        raw = first_dict

    if not isinstance(raw, dict):
        return {fallback_field: stripped}

    # ``{"objects": [{...}]}`` - the shared prompt shape leaks into these helpers.
    for key in _LIST_KEYS:
        value = raw.get(key)
        if isinstance(value, list):
            first_dict = next((item for item in value if isinstance(item, dict)), None)
            if first_dict is not None:
                raw = first_dict
                break

    result: dict[str, str] = {}
    for key, value in raw.items():
        if key.startswith("_") or key == "bbox":
            continue
        result[str(key)] = _as_text(value)

    if not result:
        return {fallback_field: stripped}
    return result


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    try:
        return dumps(value, indent=None)
    except Exception:  # noqa: BLE001
        return str(value)
