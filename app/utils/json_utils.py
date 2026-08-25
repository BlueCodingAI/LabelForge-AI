"""JSON reading, writing and diffing helpers.

Everything here is defensive: imported files are attacker-adjacent data. No
function in this module ever evaluates content, and all of them return errors
rather than raising for malformed input where a caller can reasonably continue.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from app.utils.paths import safe_long_path

__all__ = [
    "JsonError",
    "read_json",
    "read_json_safe",
    "read_jsonl",
    "write_json_atomic",
    "write_jsonl_atomic",
    "dumps",
    "to_jsonable",
    "extract_json_object",
    "deep_equal",
    "FieldDiff",
    "diff_records",
    "deep_merge",
    "flatten",
    "describe_json_error",
]

#: Refuse to parse absurdly large annotation files (protects the UI thread).
MAX_JSON_BYTES = 256 * 1024 * 1024


class JsonError(ValueError):
    """Raised when a JSON document cannot be read or is the wrong shape."""

    def __init__(self, message: str, *, path: Path | None = None, line: int | None = None):
        super().__init__(message)
        self.message = message
        self.path = path
        self.line = line

    def __str__(self) -> str:
        location = f" ({self.path.name}" if self.path else ""
        if location and self.line:
            location += f", line {self.line}"
        if location:
            location += ")"
        return f"{self.message}{location}"


# ---------------------------------------------------------------------------
# Serialisation of exotic values
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Convert Python values into JSON-safe equivalents.

    Enum members become their value, datetimes become ISO-8601 strings, Paths
    become forward-slashed strings, and anything unrecognised becomes ``str``
    rather than raising mid-export.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return to_jsonable(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return to_jsonable(value.model_dump(mode="json"))
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def dumps(value: Any, *, indent: int | None = 2, sort_keys: bool = False) -> str:
    """``json.dumps`` with the project's conventions applied."""
    return json.dumps(
        to_jsonable(value),
        indent=indent,
        ensure_ascii=False,
        sort_keys=sort_keys,
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_json(path: Path | str) -> Any:
    """Read a JSON document.

    Raises:
        JsonError: for missing files, encoding problems, oversize files and
            syntax errors, always with a message a user can act on.
    """
    file_path = Path(path)
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise JsonError(f"Cannot read file: {exc.strerror or exc}", path=file_path) from exc
    if size > MAX_JSON_BYTES:
        raise JsonError(
            f"File is too large to parse ({size / 1024 / 1024:.0f} MB)", path=file_path
        )

    try:
        raw = Path(safe_long_path(file_path)).read_bytes()
    except OSError as exc:
        raise JsonError(f"Cannot read file: {exc.strerror or exc}", path=file_path) from exc

    text = _decode(raw, file_path)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise JsonError(describe_json_error(exc), path=file_path, line=exc.lineno) from exc


def read_json_safe(path: Path | str) -> tuple[Any, str | None]:
    """Non-raising variant: returns ``(data, error_message)``."""
    try:
        return read_json(path), None
    except JsonError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 - a corrupt file must not kill an import
        return None, f"Unexpected error reading {Path(path).name}: {exc}"


def read_jsonl(path: Path | str) -> Iterator[tuple[int, Any, str | None]]:
    """Stream a JSON Lines file.

    Yields ``(line_number, parsed_value, error)``; a malformed line reports an
    error and parsing continues with the next one.
    """
    file_path = Path(path)
    try:
        handle = open(safe_long_path(file_path), "r", encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise JsonError(f"Cannot read file: {exc.strerror or exc}", path=file_path) from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield line_number, json.loads(stripped), None
            except json.JSONDecodeError as exc:
                yield line_number, None, describe_json_error(exc)


def _decode(raw: bytes, path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise JsonError("File is not valid text (unrecognised encoding)", path=path)


def describe_json_error(exc: json.JSONDecodeError) -> str:
    """Turn a decoder error into something a user can act on."""
    message = exc.msg
    hint = ""
    lowered = message.lower()
    if "expecting property name" in lowered:
        hint = " — check for a trailing comma or an unquoted key"
    elif "expecting value" in lowered:
        hint = " — a value is missing, or the file is empty"
    elif "expecting ',' delimiter" in lowered:
        hint = " — a comma is missing between items"
    elif "unterminated string" in lowered:
        hint = " — a quote was never closed"
    elif "extra data" in lowered:
        hint = " — the document contains content after the top-level value"
    return f"{message} at line {exc.lineno}, column {exc.colno}{hint}"


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_json_atomic(
    path: Path | str,
    data: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> None:
    """Write JSON via a temporary file + replace, so a crash cannot truncate.

    Raises:
        OSError: if the destination cannot be written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dumps(data, indent=indent, sort_keys=sort_keys)
    _atomic_write_text(target, payload)


def write_jsonl_atomic(path: Path | str, rows: Any) -> int:
    """Write an iterable of records as JSON Lines. Returns the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    count = 0
    for row in rows:
        lines.append(json.dumps(to_jsonable(row), ensure_ascii=False))
        count += 1
    _atomic_write_text(target, "\n".join(lines) + ("\n" if lines else ""))
    return count


def _atomic_write_text(target: Path, text: str) -> None:
    directory = target.parent
    handle_fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(directory)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(safe_long_path(temp_path), safe_long_path(target))
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Parsing model output
# ---------------------------------------------------------------------------


def extract_json_object(text: str) -> Any:
    """Pull a JSON value out of a model response.

    Handles the three things language models actually do: fenced code blocks,
    leading prose, and trailing commentary. Returns the parsed value.

    Raises:
        JsonError: when no parsable JSON value can be located.
    """
    if not text or not text.strip():
        raise JsonError("Model returned an empty response")

    candidate = text.strip()

    # 1. Fenced block, optionally tagged ```json
    fenced = _extract_fenced(candidate)
    if fenced is not None:
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            candidate = fenced

    # 2. Straight parse
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # 3. Balanced-delimiter scan for the first complete object or array
    for opener, closer in (("{", "}"), ("[", "]")):
        block = _find_balanced(candidate, opener, closer)
        if block is not None:
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue

    preview = candidate[:160].replace("\n", " ")
    raise JsonError(f"No JSON object found in model response. Response began: {preview!r}")


def _extract_fenced(text: str) -> str | None:
    start = text.find("```")
    if start < 0:
        return None
    after = text.find("\n", start)
    if after < 0:
        return None
    end = text.find("```", after)
    body = text[after + 1 : end if end > 0 else len(text)]
    return body.strip() or None


def _find_balanced(text: str, opener: str, closer: str) -> str | None:
    """Locate the first balanced ``opener…closer`` block, ignoring strings."""
    start = text.find(opener)
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


# ---------------------------------------------------------------------------
# Comparison / diffing
# ---------------------------------------------------------------------------


def deep_equal(a: Any, b: Any) -> bool:
    """Structural equality that treats ``1`` and ``1.0`` as equal.

    ``bool`` is deliberately *not* interchangeable with ``0``/``1``: a model
    suggesting ``true`` where the annotation stores ``1`` is a real change to a
    field's type and must show up in the suggestion diff.
    """
    a_is_bool, b_is_bool = isinstance(a, bool), isinstance(b, bool)
    if a_is_bool or b_is_bool:
        return a is b if a_is_bool and b_is_bool else False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(deep_equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(deep_equal(x, y) for x, y in zip(a, b))
    return a == b


@dataclass(slots=True)
class FieldDiff:
    """One row of an AI-suggestion diff table."""

    path: str
    current: Any
    suggested: Any
    status: str  # "added" | "changed" | "removed" | "unchanged"

    @property
    def is_change(self) -> bool:
        return self.status != "unchanged"

    def render_current(self) -> str:
        return _render_value(self.current)

    def render_suggested(self) -> str:
        return _render_value(self.suggested)


def _render_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value if value else "—"
    if isinstance(value, (dict, list)):
        return dumps(value, indent=None)
    return str(value)


def diff_records(
    current: dict[str, Any],
    suggested: dict[str, Any],
    *,
    include_unchanged: bool = False,
) -> list[FieldDiff]:
    """Compare two flat annotation records, one row per differing key.

    Nested objects are compared as a whole so the diff stays readable; the
    detail view can render their JSON.
    """
    diffs: list[FieldDiff] = []
    keys: list[str] = list(current.keys())
    keys.extend(key for key in suggested if key not in current)

    for key in keys:
        in_current = key in current
        in_suggested = key in suggested
        current_value = current.get(key)
        suggested_value = suggested.get(key)

        if in_current and not in_suggested:
            status = "unchanged"  # the model simply did not mention it
        elif not in_current and in_suggested:
            status = "added"
        elif deep_equal(current_value, suggested_value):
            status = "unchanged"
        else:
            status = "changed"

        if status == "unchanged" and not include_unchanged:
            continue
        diffs.append(
            FieldDiff(
                path=key,
                current=current_value,
                suggested=suggested_value if in_suggested else current_value,
                status=status,
            )
        )
    return diffs


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into a copy of ``base``."""
    result = dict(base)
    for key, value in overlay.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = deep_merge(existing, value)
        else:
            result[key] = value
    return result


def flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into ``{"a.b": value}`` form."""
    out: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict) and value:
                out.update(flatten(value, path))
            else:
                out[path] = value
    elif prefix:
        out[prefix] = data
    return out
