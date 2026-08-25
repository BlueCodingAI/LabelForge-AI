"""Filesystem helpers.

Handles the two Windows-specific concerns the application cares about:
long paths (``\\\\?\\`` prefixing) and case-insensitive path identity.
Also resolves resource locations so that a PyInstaller build keeps working.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

from app.constants import APP_SHORT_NAME, SUPPORTED_IMAGE_EXTENSIONS

__all__ = [
    "app_root",
    "resource_path",
    "styles_dir",
    "icons_dir",
    "user_data_dir",
    "logs_dir",
    "cache_dir",
    "ensure_dir",
    "is_image_file",
    "iter_image_files",
    "safe_long_path",
    "same_path",
    "normalise_key",
    "sanitize_filename",
    "unique_path",
    "is_within",
    "relative_or_absolute",
    "human_size",
]

_WINDOWS = sys.platform.startswith("win")
_MAX_LEGACY_PATH = 240


# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------


def app_root() -> Path:
    """Directory containing the application package.

    Works both from source and from a PyInstaller one-file bundle, where
    resources are unpacked into ``sys._MEIPASS``.
    """
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        return Path(bundle_dir)
    return Path(__file__).resolve().parents[2]


def resource_path(*parts: str) -> Path:
    """Absolute path to a file under ``resources/``."""
    return app_root().joinpath("resources", *parts)


def styles_dir() -> Path:
    return resource_path("styles")


def icons_dir() -> Path:
    return resource_path("icons")


def user_data_dir() -> Path:
    """Per-user writable directory for logs, caches and settings."""
    if _WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME")
        root = Path(base) if base else Path.home() / ".local" / "share"
    return root / APP_SHORT_NAME


def logs_dir() -> Path:
    return ensure_dir(user_data_dir() / "logs")


def cache_dir() -> Path:
    return ensure_dir(user_data_dir() / "cache")


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if missing; returns it for chaining."""
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def is_image_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def iter_image_files(
    folder: Path | str,
    *,
    recursive: bool = True,
    follow_symlinks: bool = False,
) -> Iterator[Path]:
    """Yield image files under ``folder`` in a stable, natural-sorted order.

    Unreadable subdirectories are skipped rather than raising, so a partially
    permission-denied tree still imports what it can.
    """
    root = Path(folder)
    if not root.is_dir():
        return

    def scan(directory: Path) -> Iterator[Path]:
        try:
            entries = sorted(
                os.scandir(directory), key=lambda e: natural_sort_key(e.name)
            )
        except (OSError, PermissionError):
            return
        subdirs: list[Path] = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=follow_symlinks):
                    if recursive:
                        subdirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=follow_symlinks) and is_image_file(
                    entry.name
                ):
                    yield Path(entry.path)
            except OSError:
                continue
        for subdir in subdirs:
            yield from scan(subdir)

    yield from scan(root)


def natural_sort_key(name: str) -> list[object]:
    """Key that orders ``img2`` before ``img10``."""
    parts = re.split(r"(\d+)", name.casefold())
    return [int(part) if part.isdigit() else part for part in parts]


# ---------------------------------------------------------------------------
# Windows long paths / identity
# ---------------------------------------------------------------------------


def safe_long_path(path: Path | str) -> str:
    """Return a string safe to hand to the OS, even beyond MAX_PATH.

    On Windows, absolute paths longer than the legacy limit are prefixed with
    ``\\\\?\\`` (or ``\\\\?\\UNC\\`` for network shares). Elsewhere this is a
    plain ``str()``.
    """
    text = str(path)
    if not _WINDOWS or len(text) < _MAX_LEGACY_PATH:
        return text
    if text.startswith("\\\\?\\"):
        return text
    absolute = os.path.abspath(text)
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute.lstrip("\\")
    return "\\\\?\\" + absolute


def normalise_key(path: Path | str) -> str:
    """Canonical comparison key for a path.

    Case-folded on Windows, forward-slashed everywhere, and Unicode-normalised
    so that decomposed filenames compare equal to composed ones.
    """
    candidate = Path(path)
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        resolved = candidate if candidate.is_absolute() else candidate.absolute()
    text = unicodedata.normalize("NFC", str(resolved)).replace("\\", "/")
    return text.casefold() if _WINDOWS else text


def same_path(a: Path | str, b: Path | str) -> bool:
    return normalise_key(a) == normalise_key(b)


def is_within(child: Path | str, parent: Path | str) -> bool:
    """True when ``child`` lies inside ``parent`` (used to block traversal)."""
    child_key = normalise_key(child)
    parent_key = normalise_key(parent).rstrip("/")
    return child_key == parent_key or child_key.startswith(parent_key + "/")


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_WINDOWS_NAMES = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def sanitize_filename(name: str, *, fallback: str = "file") -> str:
    """Make ``name`` safe to write on Windows and POSIX alike.

    Strips path separators (so an imported record can never write outside the
    export folder), control characters and reserved device names.
    """
    cleaned = _INVALID_FILENAME_CHARS.sub("_", str(name)).strip().strip(".")
    cleaned = cleaned.replace("..", "_")
    if not cleaned:
        return fallback
    stem = cleaned.split(".")[0].upper()
    if stem in _RESERVED_WINDOWS_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned[:200]


def unique_path(path: Path, *, taken: Iterable[str] = ()) -> Path:
    """Return ``path`` or the first free ``name_1``, ``name_2`` … variant."""
    taken_keys = {normalise_key(t) for t in taken}
    if not path.exists() and normalise_key(path) not in taken_keys:
        return path
    stem, suffix, parent = path.stem, path.suffix, path.parent
    for index in range(1, 10000):
        candidate = parent / f"{stem}_{index}{suffix}"
        if not candidate.exists() and normalise_key(candidate) not in taken_keys:
            return candidate
    return parent / f"{stem}_{os.getpid()}{suffix}"


def relative_or_absolute(path: Path, base: Path | None) -> str:
    """Path relative to ``base`` when possible, otherwise absolute."""
    if base is None:
        return str(path)
    try:
        return str(path.relative_to(base)).replace("\\", "/")
    except ValueError:
        return str(path)


def human_size(num_bytes: float) -> str:
    """Format a byte count for display."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024.0 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"
