"""Rotating file logging plus payload redaction.

Two rules drive this module:

* API keys never reach the log.
* Base64 image payloads never reach the log (a single frame would otherwise
  fill a rotation window).
"""

from __future__ import annotations

import logging
import logging.handlers
import re
import sys
from pathlib import Path
from typing import Any, Final

from app.constants import (
    APP_NAME,
    APP_VERSION,
    LOG_BACKUP_COUNT,
    LOG_FILE_NAME,
    LOG_MAX_BYTES,
)
from app.utils.paths import logs_dir

__all__ = [
    "configure_logging",
    "get_logger",
    "log_file_path",
    "redact",
    "RedactingFilter",
]

_CONFIGURED = False

#: ``data:image/png;base64,AAAA…`` and bare long base64 runs.
_DATA_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{16,}"
)
_LONG_B64_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9+/]{512,}={0,2}")

#: ``Bearer sk-…``, ``"api_key": "…"``, ``api-key=…``
_BEARER_RE: Final[re.Pattern[str]] = re.compile(
    r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE
)
_KEY_FIELD_RE: Final[re.Pattern[str]] = re.compile(
    r'((?:api[_-]?key|authorization|token|password|secret)"?\s*[:=]\s*"?)'
    r"([^\s\",}]{4,})",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    """Strip credentials and image payloads from a string."""
    if not text:
        return text
    text = _DATA_URI_RE.sub("data:image/…;base64,<redacted>", text)
    text = _LONG_B64_RE.sub("<base64 redacted>", text)
    text = _BEARER_RE.sub(r"\1<redacted>", text)
    text = _KEY_FIELD_RE.sub(r"\1<redacted>", text)
    return text


class RedactingFilter(logging.Filter):
    """Applies :func:`redact` to every message and argument."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            if isinstance(record.msg, str):
                record.msg = redact(record.msg)
            if record.args:
                if isinstance(record.args, dict):
                    record.args = {
                        key: redact(value) if isinstance(value, str) else value
                        for key, value in record.args.items()
                    }
                elif isinstance(record.args, tuple):
                    record.args = tuple(
                        redact(arg) if isinstance(arg, str) else arg for arg in record.args
                    )
        except Exception:  # noqa: BLE001 - logging must never raise
            pass
        return True


class _SafeStreamHandler(logging.StreamHandler):
    """Console handler that tolerates a missing or non-UTF-8 stdout.

    A PyInstaller ``--windowed`` build has no console at all, and legacy
    Windows terminals raise ``UnicodeEncodeError`` on box-drawing characters.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if self.stream is None:
                return
            super().emit(record)
        except (UnicodeEncodeError, ValueError, OSError):
            try:
                message = self.format(record).encode("ascii", "replace").decode("ascii")
                self.stream.write(message + self.terminator)
                self.flush()
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass


def log_file_path() -> Path:
    return logs_dir() / LOG_FILE_NAME


def configure_logging(
    *,
    level: int | str = logging.INFO,
    console: bool = True,
    log_dir: Path | None = None,
) -> Path:
    """Install rotating file + console handlers. Returns the log file path.

    Safe to call twice; the second call only adjusts the level.
    """
    global _CONFIGURED

    root = logging.getLogger()
    resolved_level = (
        logging.getLevelName(level.upper()) if isinstance(level, str) else level
    )
    if not isinstance(resolved_level, int):
        resolved_level = logging.INFO

    target_dir = log_dir or logs_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / LOG_FILE_NAME

    if _CONFIGURED:
        root.setLevel(resolved_level)
        return path

    root.setLevel(resolved_level)
    redacting = RedactingFilter()

    file_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-34s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            path,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
            delay=True,
        )
        file_handler.setFormatter(file_formatter)
        file_handler.addFilter(redacting)
        root.addHandler(file_handler)
    except OSError:
        # A read-only or missing profile directory must not stop the app.
        pass

    if console:
        console_handler = _SafeStreamHandler(stream=sys.stderr)
        console_handler.setFormatter(
            logging.Formatter("%(levelname)-7s %(name)s: %(message)s")
        )
        console_handler.addFilter(redacting)
        root.addHandler(console_handler)

    # Third-party chatter that is never useful here.
    for noisy in ("httpx", "httpcore", "urllib3", "PIL", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    logging.getLogger(__name__).info(
        "%s %s starting — log file: %s", APP_NAME, APP_VERSION, path
    )
    return path


def get_logger(name: str) -> logging.Logger:
    """Module-level logger; ``name`` is usually ``__name__``."""
    return logging.getLogger(name)


def log_exception(logger: logging.Logger, message: str, exc: BaseException, **context: Any) -> None:
    """Log an exception with structured context, redacted."""
    extra = " ".join(f"{k}={redact(str(v))}" for k, v in context.items())
    suffix = f" [{extra}]" if extra else ""
    logger.error("%s: %s%s", message, exc, suffix, exc_info=exc)
