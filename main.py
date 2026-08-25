#!/usr/bin/env python3
"""LabelForge AI -- entry point.

Usage::

    python main.py                       # start with the last project
    python main.py path/to/project.lfproj
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running from a checkout without installing the package.
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _check_dependencies() -> None:
    """Fail with an actionable message rather than a bare ImportError."""
    missing: list[tuple[str, str]] = []
    for module, package in (
        ("PyQt6.QtWidgets", "PyQt6"),
        ("pydantic", "pydantic"),
        ("PIL", "Pillow"),
        ("httpx", "httpx"),
    ):
        try:
            __import__(module)
        except ImportError:
            missing.append((module, package))
    if missing:
        names = ", ".join(package for _, package in missing)
        sys.stderr.write(
            f"\n{'-' * 68}\n"
            f"LabelForge AI cannot start: missing dependencies: {names}\n\n"
            f"Create a virtual environment and install the requirements:\n\n"
            f"    python -m venv .venv\n"
            f"    .venv\\Scripts\\activate      (Windows)\n"
            f"    source .venv/bin/activate    (macOS / Linux)\n"
            f"    pip install -r requirements.txt\n"
            f"{'-' * 68}\n\n"
        )
        raise SystemExit(2)


def main() -> int:
    _check_dependencies()

    # Qt reads these before QApplication exists, so they must be set first.
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    os.environ.setdefault("QT_SCALE_FACTOR_ROUNDING_POLICY", "PassThrough")

    from app.application import run

    return run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
