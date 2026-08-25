"""Everything that knows the shape of an OpenAI chat-completions request.

No other module in the application may construct a ``messages`` array, a
``response_format`` block or a ``data:`` image part. Keeping that knowledge in
one file is what makes a second dialect (Ollama native, vLLM extensions) a new
module rather than a rewrite.

The file also owns prompt-variable construction, because the variables and the
payload are two halves of the same contract with the model.
"""

from __future__ import annotations

import json
from typing import Any, Final, Literal

from app.models.annotation import Annotation
from app.models.dataset import ImageRecord
from app.models.model_config import ModelServerConfig
from app.models.schema import DatasetSchema
from app.utils.json_utils import deep_merge, dumps

__all__ = [
    "JsonMode",
    "JSON_MODE_LADDER",
    "downgrade_json_mode",
    "build_chat_payload",
    "build_prompt_variables",
    "estimate_payload_bytes",
    "summarize_payload",
    "payload_has_image",
    "human_bytes",
]

#: How hard we ask the server to constrain its output.
#:
#: ``schema`` - full JSON-Schema grammar (recent llama.cpp, vLLM, TGI)
#: ``object`` - "must be valid JSON" only (older llama.cpp, most proxies)
#: ``none``   - nothing but the prompt (everything else)
JsonMode = Literal["schema", "object", "none"]

JSON_MODE_LADDER: Final[tuple[JsonMode, ...]] = ("schema", "object", "none")

#: Name attached to the schema in ``response_format``; some servers log it.
_SCHEMA_NAME: Final[str] = "annotation"

#: Sent as ``model`` when neither the config nor the caller names one.
#: llama.cpp ignores the field entirely; naming *something* keeps stricter
#: proxies from rejecting the request outright.
_FALLBACK_MODEL: Final[str] = "default"


def downgrade_json_mode(mode: str) -> JsonMode | None:
    """The next-weakest JSON constraint, or ``None`` at the bottom rung.

    Used by the client to walk down the ladder when a server answers 400 to a
    ``response_format`` it does not implement - which is how llama.cpp builds
    without grammar support behave.
    """
    try:
        index = JSON_MODE_LADDER.index(mode)  # type: ignore[arg-type]
    except ValueError:
        return None
    if index + 1 >= len(JSON_MODE_LADDER):
        return None
    return JSON_MODE_LADDER[index + 1]


def build_chat_payload(
    config: ModelServerConfig,
    system: str,
    user: str,
    *,
    image_data_uri: str | None = None,
    json_schema: dict[str, Any] | None = None,
    json_mode: JsonMode = "schema",
    temperature: float | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Assemble a ``/chat/completions`` request body.

    Two details are load-bearing and easy to get wrong:

    * The user message is a **plain string** unless an image is attached. Many
      llama.cpp builds reject the multipart content array for a text-only model
      with an unhelpful 500, so the array form is used only when it is needed.
    * ``config.extra_body`` is merged **last** and can therefore override
      anything computed here. That is deliberate - it is the user's escape hatch
      for server-specific knobs (``cache_prompt``, ``grammar``,
      ``chat_template_kwargs``) that this application will never model.
    """
    messages: list[dict[str, Any]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system})

    if image_data_uri:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": image_data_uri}},
        ]
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": user})

    payload: dict[str, Any] = {
        "model": model or config.model_id or _FALLBACK_MODEL,
        "messages": messages,
        "temperature": (
            float(temperature) if temperature is not None else float(config.temperature)
        ),
        "max_tokens": (
            int(max_tokens) if max_tokens is not None else int(config.max_tokens)
        ),
    }
    if stream:
        payload["stream"] = True

    response_format = _response_format(json_mode, json_schema)
    if response_format is not None:
        payload["response_format"] = response_format

    if config.extra_body:
        payload = deep_merge(payload, config.extra_body)
    return payload


def _response_format(
    json_mode: str, json_schema: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Translate a ladder rung into a ``response_format`` block.

    Asking for ``schema`` without a schema degrades to no constraint rather than
    sending ``"schema": null``, which some servers answer with a 500.
    """
    if json_mode == "schema" and json_schema:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": _SCHEMA_NAME,
                "schema": json_schema,
                "strict": True,
            },
        }
    if json_mode == "object":
        return {"type": "json_object"}
    return None


# ---------------------------------------------------------------------------
# Prompt variables
# ---------------------------------------------------------------------------


def build_prompt_variables(
    schema: DatasetSchema,
    record: ImageRecord,
    annotation: Annotation | None = None,
    custom_instruction: str = "",
) -> dict[str, Any]:
    """Produce every variable named in ``TEMPLATE_VARIABLES``.

    Templates are user-editable, so a missing key would leave a literal
    ``{{image_width}}`` in the request. Every documented variable is therefore
    always present, even when its value is unknown.

    ``existing_annotation`` is compact (indent-free) JSON: pretty-printing costs
    a few hundred tokens per object for no benefit to the model, and provenance
    metadata is stripped for the same reason.

    When ``annotation`` is given the variables describe that single object -
    ``existing_annotation`` narrows to it and ``selected_bbox`` is filled - so
    the "selected object" templates stay focused on what the user picked.
    """
    if annotation is not None:
        existing: Any = annotation.to_record(include_metadata=False, bbox_as_int=True)
    else:
        existing = record.to_annotation_records(
            include_metadata=False, bbox_as_int=True
        )

    selected_bbox = ""
    if annotation is not None and annotation.bbox is not None:
        selected_bbox = json.dumps(annotation.bbox.to_list(as_int=True))

    return {
        "schema": schema.describe_for_prompt(),
        "existing_annotation": dumps(existing, indent=None),
        "image_width": record.width if record.width > 0 else "unknown",
        "image_height": record.height if record.height > 0 else "unknown",
        "filename": record.file_name,
        "selected_bbox": selected_bbox,
        "custom_instruction": custom_instruction or "",
        "label_values": _label_values(schema, record),
        "object_count": record.annotation_count,
        "json_schema": dumps(schema.response_json_schema(), indent=None),
    }


def _label_values(schema: DatasetSchema, record: ImageRecord) -> str:
    """Comma-separated vocabulary for the label field.

    Falls back to the labels actually present on the image when the label field
    is free text, so the prompt can still steer the model toward the wording the
    dataset already uses.
    """
    options = schema.enum_options(schema.label_field)
    if options:
        return ", ".join(options)
    seen: list[str] = []
    for annotation in record.annotations:
        value = annotation.get_field(schema.label_field)
        if value in (None, ""):
            continue
        text = str(value)
        if text not in seen:
            seen.append(text)
    return ", ".join(seen)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------


def payload_has_image(payload: dict[str, Any]) -> bool:
    """True when any message carries an ``image_url`` part."""
    for message in payload.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def estimate_payload_bytes(payload: Any) -> int:
    """Approximate serialised size, computed without building the JSON string.

    Exists so the client can log "sent 1.4 MB" instead of the payload: a single
    base64 frame would otherwise fill a whole log rotation window, and the
    redaction filter is a safety net rather than a licence to dump it.
    """
    if payload is None:
        return 4
    if isinstance(payload, bool):
        return 4 if payload else 5
    if isinstance(payload, (int, float)):
        return len(repr(payload))
    if isinstance(payload, str):
        # +2 for the surrounding quotes.
        return len(payload.encode("utf-8", errors="replace")) + 2
    if isinstance(payload, dict):
        total = 2
        for key, value in payload.items():
            total += len(str(key).encode("utf-8", errors="replace")) + 4
            total += estimate_payload_bytes(value)
        return total
    if isinstance(payload, (list, tuple, set, frozenset)):
        items = list(payload)
        return (
            2
            + sum(estimate_payload_bytes(item) for item in items)
            + max(0, len(items) - 1)
        )
    return len(str(payload)) + 2


def human_bytes(size: int) -> str:
    """Compact size for a log line."""
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def summarize_payload(payload: dict[str, Any]) -> str:
    """Log-safe one-liner: model, message count, image flag, size.

    Deliberately returns no message text at all.
    """
    messages = payload.get("messages") or []
    response_format = payload.get("response_format")
    mode = response_format.get("type") if isinstance(response_format, dict) else "none"
    return (
        f"model={payload.get('model')!r} messages={len(messages)} "
        f"image={'yes' if payload_has_image(payload) else 'no'} "
        f"max_tokens={payload.get('max_tokens')} response_format={mode} "
        f"size={human_bytes(estimate_payload_bytes(payload))}"
    )
