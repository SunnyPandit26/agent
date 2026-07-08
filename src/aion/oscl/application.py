"""Application registration, launching, and window activation manager for OSCL."""

from __future__ import annotations

import subprocess
import sys

from .process import ProcessInfo, ProcessManager


class ApplicationManager:
    """Manages system applications registration, execution, and verification."""

    def __init__(self, process_manager: ProcessManager | None = None) -> None:
        self._process_manager = process_manager or ProcessManager()
        self._is_windows = sys.platform == "win32"
        # Registered application names map to executable paths
        self._registry: dict[str, str] = {
            "notepad": "notepad.exe" if self._is_windows else "notepad",
            "calculator": "calc.exe" if self._is_windows else "bc",
            "cmd": "cmd.exe" if self._is_windows else "bash",
            "powershell": "powershell.exe",
        }

    def register_application(self, name: str, path_or_command: str) -> None:
        """Register a custom application command name mapping."""
        self._registry[name.lower()] = path_or_command

    def get_registered_applications(self) -> dict[str, str]:
        """Get copy of registered application list."""
        return dict(self._registry)

    def is_running(self, app_name: str) -> bool:
        """Check if an application (by registered name or executable name) is currently active."""
        exec_name = self._registry.get(app_name.lower(), app_name)
        procs = self._process_manager.find_process(exec_name)
        if procs:
            return True
        procs2 = self._process_manager.find_process(app_name)
        return len(procs2) > 0

    def launch_application(self, app_name: str, args: list[str] | None = None) -> int | None:
        """Start a registered application. Returns the PID if successful."""
        cmd = self._registry.get(app_name.lower(), app_name)
        full_cmd = [cmd] + (args or [])
        try:
            proc = subprocess.Popen(full_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return proc.pid
        except Exception:
            return None

    def close_application(self, app_name: str) -> bool:
        """Close all process instances of an application by name."""
        exec_name = self._registry.get(app_name.lower(), app_name)
        procs = self._process_manager.find_process(exec_name)
        if not procs:
            procs = self._process_manager.find_process(app_name)

        if not procs:
            return False

        success = True
        for p in procs:
            if not self._process_manager.kill_process(p.pid):
                success = False
        return success

    def restart_application(self, app_name: str) -> int | None:
        """Shutdown and relaunch an application."""
        self.close_application(app_name)
        return self.launch_application(app_name)

    def get_process_info(self, app_name: str) -> list[ProcessInfo]:
        """Retrieve process metadata matching application name."""
        exec_name = self._registry.get(app_name.lower(), app_name)
        procs = self._process_manager.find_process(exec_name)
        if not procs:
            procs = self._process_manager.find_process(app_name)
        return procs

    def bring_to_foreground(self, app_name: str) -> bool:
        """Bring the application's main window to the foreground."""
        if not self._is_windows:
            return False

        procs = self.get_process_info(app_name)
        if not procs:
            return False

        target_pids = {p.pid for p in procs}

        import ctypes

        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        found_hwnd = None

        def callback(hwnd, extra):
            nonlocal found_hwnd
            pid = ctypes.c_ulong()
            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value in target_pids:
                if ctypes.windll.user32.IsWindowVisible(hwnd):
                    found_hwnd = hwnd
                    return 0
            return 1

        ctypes.windll.user32.EnumWindows(EnumWindowsProc(callback), None)

        if found_hwnd:
            ctypes.windll.user32.ShowWindow(found_hwnd, 9)
            ctypes.windll.user32.SetForegroundWindow(found_hwnd)
            return True

        return False
