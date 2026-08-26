"""Launch behaviour.

Starting the application must never be the moment a user first sees an error.
A stale recent entry, a deleted project or a cleaned-up temp directory are all
normal, and none of them is something the user asked for on this launch.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest


class TestRecentProjects:
    def test_restore_is_off_by_default(self, isolated_settings: Any) -> None:
        """A clean, empty project is the predictable landing state."""
        assert isolated_settings.restore_last_project is False

    def test_temp_paths_are_never_recorded(self, isolated_settings: Any) -> None:
        """Scratch projects must not reach the Open Recent menu.

        A project written into the OS temp directory is transient by
        definition -- a test run or a staging area -- and offering it later
        only produces a "file not found" once the directory is cleaned up.
        """
        settings = isolated_settings
        before = settings.recent_projects()
        temp_project = Path(tempfile.gettempdir()) / "scratch" / "p.lfproj"
        settings.add_recent_project(temp_project)
        assert settings.recent_projects() == before

    def test_temp_paths_already_stored_are_filtered_out(
        self, isolated_settings: Any
    ) -> None:
        """Entries recorded by an earlier version must stop being offered."""
        import json

        settings = isolated_settings
        temp_root = Path(tempfile.gettempdir())
        settings._set(  # noqa: SLF001 - deliberately seeding a legacy value
            "recent/projects",
            json.dumps(
                [
                    str(temp_root / "tmpabc" / "p.vdsproj"),
                    str(temp_root / "pytest-of-x" / "q.lfproj"),
                ]
            ),
        )
        assert settings.recent_projects() == []

    def test_real_paths_still_work(
        self, isolated_settings: Any, tmp_path_factory: Any
    ) -> None:
        """The filter must not swallow projects outside the temp directory."""
        settings = isolated_settings
        # pytest's tmp_path lives under temp, so use an explicit non-temp path.
        project = Path(__file__).resolve().parent / "_fake_project.lfproj"
        project.write_text("{}", encoding="utf-8")
        try:
            settings.add_recent_project(project)
            assert any(
                p.name == "_fake_project.lfproj" for p in settings.recent_projects()
            )
        finally:
            settings.remove_recent_project(project)
            project.unlink(missing_ok=True)


class TestStartup:
    def _window(self, qapp: Any, theme: Any) -> Any:
        from app.settings import Settings
        from app.ui.main_window import MainWindow

        return MainWindow(theme, Settings.instance())

    def test_starts_on_an_empty_project(self, qapp: Any, theme: Any) -> None:
        import app.application as application_module

        window = self._window(qapp, theme)
        try:
            application_module._open_startup_project(  # noqa: SLF001
                window, _FakeApp(window._settings), ["main.py"]
            )
            service = window.dataset_service
            assert service.image_count == 0
            assert service.project.file_path is None
            assert not service.has_unsaved_changes
        finally:
            window._suppress_close_prompt = True
            window.close()

    def test_a_dead_recent_entry_is_skipped_quietly(
        self, qapp: Any, theme: Any, isolated_settings: Any, monkeypatch: Any
    ) -> None:
        """No modal on launch for a file the user did not ask to open."""
        import app.application as application_module

        window = self._window(qapp, theme)
        shown: list[str] = []
        monkeypatch.setattr(
            window, "open_project", lambda *a, **k: shown.append(a) or False
        )
        isolated_settings.restore_last_project = True
        try:
            application_module._open_startup_project(  # noqa: SLF001
                window, _FakeApp(isolated_settings, ["D:/nope/ghost.lfproj"]), ["main.py"]
            )
            # The path does not exist, so open_project must never be reached.
            assert shown == []
        finally:
            isolated_settings.restore_last_project = False
            window._suppress_close_prompt = True
            window.close()

    def test_open_project_can_fail_silently(
        self, qapp: Any, theme: Any, tmp_path: Path
    ) -> None:
        """``report_errors=False`` is what keeps startup quiet."""
        from PyQt6.QtWidgets import QMessageBox

        window = self._window(qapp, theme)
        shown: list[str] = []
        original = QMessageBox.critical
        QMessageBox.critical = staticmethod(  # type: ignore[assignment]
            lambda *a, **k: shown.append(a) or QMessageBox.StandardButton.Ok
        )
        broken = tmp_path / "broken.lfproj"
        broken.write_text("{not json", encoding="utf-8")
        try:
            assert window.open_project(broken, report_errors=False) is False
            assert shown == [], "quiet mode must not raise a dialog"

            assert window.open_project(broken, report_errors=True) is False
            assert shown, "an explicit open should still report the failure"
        finally:
            QMessageBox.critical = original  # type: ignore[assignment]
            window._suppress_close_prompt = True
            window.close()


class _FakeApp:
    """Minimal stand-in for StudioApplication's startup surface."""

    def __init__(self, settings: Any, recents: list[str] | None = None) -> None:
        self.settings = _FakeSettings(settings, recents)


class _FakeSettings:
    def __init__(self, real: Any, recents: list[str] | None) -> None:
        self._real = real
        self._recents = [Path(p) for p in (recents or [])]

    @property
    def restore_last_project(self) -> bool:
        return self._real.restore_last_project

    def recent_projects(self) -> list[Path]:
        return self._recents or self._real.recent_projects()
