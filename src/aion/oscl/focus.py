"""Window and input focus tracking layer for OSCL."""

from __future__ import annotations

import sys
from typing import Any

from .process import ProcessManager
from .window import WindowInfo, WindowManager


class FocusManager:
    """Monitors foreground window focus and resolves process ownership."""

    def __init__(
        self,
        window_manager: WindowManager | None = None,
        process_manager: ProcessManager | None = None,
    ) -> None:
        self._window_manager = window_manager or WindowManager()
        self._process_manager = process_manager or ProcessManager()
        self._is_windows = sys.platform == "win32"

    def get_focused_window(self) -> WindowInfo | None:
        """Query the currently active foreground window."""
        return self._window_manager.get_active_window()

    def get_focused_application(self) -> str | None:
        """Resolve the name of the application owning the focused window."""
        win = self.get_focused_window()
        if not win:
            return None

        procs = self._process_manager.list_processes()
        for p in procs:
            if p.pid == win.pid:
                return p.name
        return None

    def get_input_ownership_details(self) -> dict[str, Any]:
        """Compile a dictionary detailing the current input focus state."""
        win = self.get_focused_window()
        app = self.get_focused_application()
        return {
            "focused_hwnd": win.hwnd if win else None,
            "focused_window_title": win.title if win else None,
            "focused_process_name": app,
            "focused_process_pid": win.pid if win else None,
        }
