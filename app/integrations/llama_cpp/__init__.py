"""llama.cpp / OpenAI-compatible integration.

Public surface of the package; importing the submodules directly is equally
valid. Nothing here touches Qt.
"""

from __future__ import annotations

from app.integrations.llama_cpp.capability_detector import ModelCapabilityDetector
from app.integrations.llama_cpp.client import LlamaCppOpenAIProvider
from app.integrations.llama_cpp.request_builder import (
    JSON_MODE_LADDER,
    JsonMode,
    build_chat_payload,
    build_prompt_variables,
    downgrade_json_mode,
    estimate_payload_bytes,
)
from app.integrations.llama_cpp.response_parser import (
    ParsedSuggestion,
    parse_annotation_response,
    parse_consistency_response,
    parse_text_improvement,
)

__all__ = [
    "LlamaCppOpenAIProvider",
    "ModelCapabilityDetector",
    "JsonMode",
    "JSON_MODE_LADDER",
    "build_chat_payload",
    "build_prompt_variables",
    "downgrade_json_mode",
    "estimate_payload_bytes",
    "ParsedSuggestion",
    "parse_annotation_response",
    "parse_consistency_response",
    "parse_text_improvement",
]
