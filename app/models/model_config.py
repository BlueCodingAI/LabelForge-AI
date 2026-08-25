"""Inference server configuration, capability descriptors and prompt templates."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Final
from urllib.parse import urlparse, urlunparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.constants import (
    DEFAULT_MODEL_MAX_TOKENS,
    DEFAULT_MODEL_TEMPERATURE,
    DEFAULT_MODEL_TIMEOUT_SECONDS,
    EXAMPLE_MODEL_BASE_URL,
    EXAMPLE_MODEL_NAME,
    AnalysisMode,
    ApiType,
    CapabilityState,
    PromptKind,
)
from app.models.annotation import new_id, utc_now

__all__ = [
    "ModelServerConfig",
    "ModelCapabilities",
    "ConnectionTestStep",
    "ConnectionTestReport",
    "PromptTemplate",
    "PromptLibrary",
    "AIHistoryEntry",
    "normalize_base_url",
    "default_prompt_library",
    "example_model_config",
]


# ---------------------------------------------------------------------------
# URL normalisation
# ---------------------------------------------------------------------------

_VERSION_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(r"/v\d+/?$")


def normalize_base_url(raw: str) -> str:
    """Normalise a user-typed server address to an OpenAI-compatible base.

    ``http://host:8080`` becomes ``http://host:8080/v1`` while an address that
    already ends in a version segment is left alone, so ``/v1`` is never
    appended twice.

    >>> normalize_base_url("http://192.168.130.162:8080")
    'http://192.168.130.162:8080/v1'
    >>> normalize_base_url("http://192.168.130.162:8080/v1/")
    'http://192.168.130.162:8080/v1'
    >>> normalize_base_url("192.168.130.162:8080")
    'http://192.168.130.162:8080/v1'
    """
    text = (raw or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = f"http://{text}"

    parsed = urlparse(text)
    if not parsed.netloc:
        return text.rstrip("/")

    path = parsed.path.rstrip("/")
    # Strip an accidentally pasted endpoint path.
    for endpoint in ("/chat/completions", "/completions", "/models", "/embeddings"):
        if path.endswith(endpoint):
            path = path[: -len(endpoint)]
            break
    path = path.rstrip("/")

    if not _VERSION_SUFFIX_RE.search(path + "/"):
        path = f"{path}/v1"

    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def server_root_url(base_url: str) -> str:
    """The scheme://host:port root, with any version path removed.

    Needed for llama.cpp-native routes such as ``/props`` and ``/health`` which
    live outside the ``/v1`` namespace.
    """
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    if not parsed.netloc:
        return base_url.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


class ModelCapabilities(BaseModel):
    """What a probed endpoint can actually do.

    Everything is tri-state: a probe that could not be performed reports
    ``UNKNOWN`` rather than guessing, because sending an image payload to a
    text-only server produces confusing server-side errors.
    """

    model_config = ConfigDict(validate_assignment=True)

    connected: bool = False
    model_name: str | None = None
    available_models: list[str] = Field(default_factory=list)
    text: CapabilityState = CapabilityState.UNKNOWN
    vision: CapabilityState = CapabilityState.UNKNOWN
    json_schema_support: CapabilityState = CapabilityState.UNKNOWN
    context_length: int | None = None
    server_kind: str | None = None
    detail: str = ""
    error: str | None = None
    probed_at: datetime | None = None

    @property
    def supports_vision(self) -> bool:
        return self.vision is CapabilityState.YES

    @property
    def analysis_mode(self) -> AnalysisMode:
        return (
            AnalysisMode.IMAGE_AND_TEXT
            if self.supports_vision
            else AnalysisMode.TEXT_ONLY
        )

    def summary_line(self) -> str:
        if not self.connected:
            return self.error or "Not connected"
        name = self.model_name or "unknown model"
        return f"{name} · Text {self.text.symbol} · Vision {self.vision.symbol}"

    @classmethod
    def disconnected(cls, error: str) -> "ModelCapabilities":
        return cls(connected=False, error=error, probed_at=utc_now())


class ConnectionTestStep(BaseModel):
    """One line of the connection-test report."""

    name: str
    ok: bool
    detail: str = ""
    skipped: bool = False

    @property
    def symbol(self) -> str:
        if self.skipped:
            return "—"
        return "✓" if self.ok else "✕"

    def render(self) -> str:
        text = f"{self.symbol} {self.name}"
        return f"{text} — {self.detail}" if self.detail else text


class ConnectionTestReport(BaseModel):
    """Full outcome of ``Test Connection``."""

    server_name: str
    base_url: str
    steps: list[ConnectionTestStep] = Field(default_factory=list)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    duration_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        return all(step.ok for step in self.steps if not step.skipped) and bool(self.steps)

    def render(self) -> str:
        return "\n".join(step.render() for step in self.steps)


# ---------------------------------------------------------------------------
# Server config
# ---------------------------------------------------------------------------


class ModelServerConfig(BaseModel):
    """A single configured inference endpoint.

    ``api_key`` is held in memory and in the *local* settings store only; the
    project serialiser strips it so that a shared ``.lfproj`` never carries a
    credential.
    """

    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=new_id)
    name: str = "Local model"
    base_url: str = ""
    api_type: ApiType = ApiType.OPENAI_COMPATIBLE
    api_key: str = ""
    model_id: str = ""
    timeout_seconds: float = DEFAULT_MODEL_TIMEOUT_SECONDS
    temperature: float = DEFAULT_MODEL_TEMPERATURE
    max_tokens: int = DEFAULT_MODEL_MAX_TOKENS
    is_default: bool = False

    #: Overrides auto-detection when a server misreports its abilities.
    force_vision: bool | None = None

    #: Extra JSON merged into every chat-completions request body.
    extra_body: dict[str, Any] = Field(default_factory=dict)

    verify_tls: bool = True

    @field_validator("name")
    @classmethod
    def _require_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model server needs a name")
        return value

    @field_validator("base_url")
    @classmethod
    def _normalise(cls, value: str) -> str:
        return normalize_base_url(value)

    @field_validator("timeout_seconds")
    @classmethod
    def _positive_timeout(cls, value: float) -> float:
        return max(1.0, float(value))

    @field_validator("temperature")
    @classmethod
    def _sane_temperature(cls, value: float) -> float:
        return min(2.0, max(0.0, float(value)))

    @field_validator("max_tokens")
    @classmethod
    def _positive_tokens(cls, value: int) -> int:
        return max(1, int(value))

    @property
    def root_url(self) -> str:
        return server_root_url(self.base_url)

    def endpoint(self, path: str) -> str:
        """Absolute URL for a ``/v1``-relative path such as ``chat/completions``."""
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def native_endpoint(self, path: str) -> str:
        """Absolute URL for a server-root path such as ``props`` or ``health``."""
        return f"{self.root_url.rstrip('/')}/{path.lstrip('/')}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def redacted(self) -> "ModelServerConfig":
        """Copy with the credential removed, safe for logs and project files."""
        clone = self.model_copy(deep=True)
        clone.api_key = ""
        return clone

    def describe(self) -> str:
        return f"{self.name} · {self.base_url or 'no address'}"


def example_model_config() -> ModelServerConfig:
    """The editable example preset created on first run."""
    return ModelServerConfig(
        name=EXAMPLE_MODEL_NAME,
        base_url=EXAMPLE_MODEL_BASE_URL,
        is_default=True,
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

#: Variables substituted into prompt templates.
TEMPLATE_VARIABLES: Final[tuple[str, ...]] = (
    "schema",
    "existing_annotation",
    "image_width",
    "image_height",
    "filename",
    "selected_bbox",
    "custom_instruction",
    "label_values",
    "object_count",
    "json_schema",
)

_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"\{\{\s*(\w+)\s*\}\}")


class PromptTemplate(BaseModel):
    """A user-editable prompt with ``{{variable}}`` placeholders."""

    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=new_id)
    kind: PromptKind = PromptKind.CUSTOM
    name: str = "Custom prompt"
    system_prompt: str = ""
    user_prompt: str = ""
    requires_vision: bool = False
    expects_json: bool = True

    def render(self, variables: dict[str, Any]) -> tuple[str, str]:
        """Substitute variables into ``(system_prompt, user_prompt)``.

        Unknown placeholders are left untouched so a typo is visible in the
        request preview rather than silently producing an empty string.
        """

        def substitute(text: str) -> str:
            def replace(match: re.Match[str]) -> str:
                key = match.group(1)
                if key in variables:
                    value = variables[key]
                    return "" if value is None else str(value)
                return match.group(0)

            return _PLACEHOLDER_RE.sub(replace, text)

        return substitute(self.system_prompt), substitute(self.user_prompt)

    def used_variables(self) -> list[str]:
        found = _PLACEHOLDER_RE.findall(self.system_prompt + "\n" + self.user_prompt)
        return sorted(set(found))

    def unknown_variables(self) -> list[str]:
        return [v for v in self.used_variables() if v not in TEMPLATE_VARIABLES]


class PromptLibrary(BaseModel):
    """The set of prompt templates stored with a project."""

    model_config = ConfigDict(validate_assignment=True)

    templates: list[PromptTemplate] = Field(default_factory=list)

    def for_kind(self, kind: PromptKind) -> PromptTemplate | None:
        for template in self.templates:
            if template.kind is kind:
                return template
        return None

    def by_id(self, template_id: str) -> PromptTemplate | None:
        for template in self.templates:
            if template.id == template_id:
                return template
        return None

    def upsert(self, template: PromptTemplate) -> None:
        templates = list(self.templates)
        for i, existing in enumerate(templates):
            if existing.id == template.id:
                templates[i] = template
                self.templates = templates
                return
        templates.append(template)
        self.templates = templates

    def remove(self, template_id: str) -> bool:
        remaining = [t for t in self.templates if t.id != template_id]
        if len(remaining) == len(self.templates):
            return False
        self.templates = remaining
        return True


_BASE_SYSTEM_PROMPT = (
    "You are assisting with visual dataset annotation.\n"
    "Inspect the supplied input if visual input is available.\n"
    "Return only structured JSON matching the supplied schema.\n"
    "Do not invent attributes that cannot be determined from the available "
    "information.\n"
    "When evidence is insufficient, use the schema's uncertainty/unknown option.\n"
    "Never wrap the JSON in prose or markdown fences."
)


def default_prompt_library() -> PromptLibrary:
    """Built-in starting templates; all are editable and saved per project."""
    return PromptLibrary(
        templates=[
            PromptTemplate(
                kind=PromptKind.FULL_IMAGE_ANALYSIS,
                name="Full Image Analysis",
                system_prompt=_BASE_SYSTEM_PROMPT,
                user_prompt=(
                    "Analyze this image and return one JSON object per visible "
                    "object of interest.\n\n"
                    "Respond with:\n"
                    '{"objects": [ <object>, ... ]}\n\n'
                    "Each <object> must match this schema:\n"
                    "{{schema}}\n\n"
                    "Image: {{filename}} ({{image_width}} x {{image_height}} pixels)\n"
                    "Bounding boxes must be [x1, y1, x2, y2] in these pixel "
                    "coordinates.\n\n"
                    "Existing annotation for reference (may be empty):\n"
                    "{{existing_annotation}}\n\n"
                    "{{custom_instruction}}"
                ),
                requires_vision=True,
            ),
            PromptTemplate(
                kind=PromptKind.SELECTED_OBJECT_ANALYSIS,
                name="Selected Object Analysis",
                system_prompt=_BASE_SYSTEM_PROMPT,
                user_prompt=(
                    "Focus only on the object inside the bounding box "
                    "{{selected_bbox}} of image {{filename}} "
                    "({{image_width}} x {{image_height}} pixels).\n\n"
                    'Respond with {"objects": [ <single object> ]} matching:\n'
                    "{{schema}}\n\n"
                    "Keep the bbox unchanged unless it clearly misses the object.\n\n"
                    "Current annotation:\n{{existing_annotation}}\n\n"
                    "{{custom_instruction}}"
                ),
                requires_vision=True,
            ),
            PromptTemplate(
                kind=PromptKind.METADATA_COMPLETION,
                name="Metadata Completion",
                system_prompt=(
                    _BASE_SYSTEM_PROMPT
                    + "\nOnly fill fields that are currently missing or empty. "
                    "Never change a field that already holds a value."
                ),
                user_prompt=(
                    "The annotation below is incomplete. Fill in only the missing "
                    "fields.\n\n"
                    "Schema:\n{{schema}}\n\n"
                    "Current annotation:\n{{existing_annotation}}\n\n"
                    'Respond with {"objects": [...]} containing the completed '
                    "objects in the same order.\n\n"
                    "{{custom_instruction}}"
                ),
            ),
            PromptTemplate(
                kind=PromptKind.REASONING_IMPROVEMENT,
                name="Reasoning Improvement",
                system_prompt=(
                    "You improve the wording of dataset annotations. You never "
                    "introduce new factual claims and never contradict the "
                    "structured fields. Return only JSON."
                ),
                user_prompt=(
                    "Rewrite the free-text reasoning below so it is clearer, "
                    "specific and free of filler, while preserving every factual "
                    "claim it already makes. Do not add observations that are not "
                    "already present.\n\n"
                    "Structured fields for context:\n{{existing_annotation}}\n\n"
                    'Respond with {"objects": [...]} keeping all other fields '
                    "unchanged.\n\n"
                    "{{custom_instruction}}"
                ),
            ),
            PromptTemplate(
                kind=PromptKind.CONSISTENCY_CHECK,
                name="Consistency Check",
                system_prompt=(
                    "You audit dataset annotations for internal contradictions. "
                    "Return only JSON. Do not claim to have seen the image unless "
                    "an image was actually provided."
                ),
                user_prompt=(
                    "Check the annotation below for contradictions between its "
                    "fields, its numeric scores and its free-text reasoning.\n\n"
                    "Schema:\n{{schema}}\n\n"
                    "Annotation:\n{{existing_annotation}}\n\n"
                    "Respond with:\n"
                    '{"issues": [{"object_index": 0, "field": "...", '
                    '"severity": "error|warning|info", "message": "..."}]}\n\n'
                    "{{custom_instruction}}"
                ),
                expects_json=True,
            ),
            PromptTemplate(
                kind=PromptKind.CUSTOM,
                name="Custom",
                system_prompt=_BASE_SYSTEM_PROMPT,
                user_prompt=(
                    "{{custom_instruction}}\n\n"
                    "Schema:\n{{schema}}\n\n"
                    "Existing annotation:\n{{existing_annotation}}"
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# AI history
# ---------------------------------------------------------------------------


class AIHistoryEntry(BaseModel):
    """One row of the AI processing history.

    Deliberately stores no image bytes and no prompt payloads large enough to
    bloat the project file.
    """

    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=new_id)
    timestamp: datetime = Field(default_factory=utc_now)
    image_name: str = ""
    image_id: str = ""
    model_name: str = ""
    template_name: str = ""
    analysis_mode: AnalysisMode = AnalysisMode.TEXT_ONLY
    duration_seconds: float = 0.0
    status: str = "ok"
    fields_changed: list[str] = Field(default_factory=list)
    objects_suggested: int = 0
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "ok"

    def summary(self) -> str:
        changed = ", ".join(self.fields_changed[:4]) if self.fields_changed else "none"
        if len(self.fields_changed) > 4:
            changed += f" (+{len(self.fields_changed) - 4})"
        return f"{self.image_name} · {self.model_name} · {changed}"
