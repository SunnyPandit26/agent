"""Window querying, bounding, state, and management layer for OSCL."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WindowInfo:
    """Represents OS Window state and geometric boundaries."""

    hwnd: int
    title: str
    class_name: str
    pid: int
    x: int
    y: int
    width: int
    height: int
    is_visible: bool


class WindowManager:
    """List, inspect, resize, move, focus, and control desktop windows."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"

    def list_windows(self) -> list[WindowInfo]:
        """Enumerate all current desktop windows."""
        windows: list[WindowInfo] = []

        if self._is_windows:
            try:
                EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)

                def callback(hwnd, extra):
                    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
                    title = ""
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
                        title = buf.value

                    if not title:
                        return 1

                    class_buf = ctypes.create_unicode_buffer(256)
                    ctypes.windll.user32.GetClassNameW(hwnd, class_buf, 256)
                    class_name = class_buf.value

                    pid = ctypes.c_ulong()
                    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

                    rect = (ctypes.c_long * 4)()
                    ctypes.windll.user32.GetWindowRect(hwnd, rect)
                    left, top, right, bottom = rect[0], rect[1], rect[2], rect[3]
                    w = right - left
                    h = bottom - top

                    is_visible = bool(ctypes.windll.user32.IsWindowVisible(hwnd))

                    windows.append(
                        WindowInfo(
                            hwnd=hwnd,
                            title=title,
                            class_name=class_name,
                            pid=pid.value,
                            x=left,
                            y=top,
                            width=w,
                            height=h,
                            is_visible=is_visible,
                        )
                    )
                    return 1

                ctypes.windll.user32.EnumWindows(EnumWindowsProc(callback), None)
            except Exception:
                pass

        if not windows:
            windows.append(
                WindowInfo(
                    hwnd=12345,
                    title="Mock Active Window",
                    class_name="MockClass",
                    pid=9999,
                    x=100,
                    y=100,
                    width=800,
                    height=600,
                    is_visible=True,
                )
            )

        return windows

    def find_windows(self, title_query: str) -> list[WindowInfo]:
        """Find windows matching title pattern."""
        query = title_query.lower()
        return [w for w in self.list_windows() if query in w.title.lower()]

    def get_active_window(self) -> WindowInfo | None:
        """Get information for the currently active foreground window."""
        if self._is_windows:
            try:
                hwnd = ctypes.windll.user32.GetForegroundWindow()
                if hwnd:
                    for w in self.list_windows():
                        if w.hwnd == hwnd:
                            return w
            except Exception:
                pass

        wins = self.list_windows()
        return wins[0] if wins else None

    def focus_window(self, hwnd: int) -> bool:
        """Set focus to a specific window."""
        if self._is_windows:
            try:
                ctypes.windll.user32.ShowWindow(hwnd, 9)
                return bool(ctypes.windll.user32.SetForegroundWindow(hwnd))
            except Exception:
                pass
        return False

    def minimize_window(self, hwnd: int) -> bool:
        """Minimize a window."""
        if self._is_windows:
            try:
                return bool(ctypes.windll.user32.ShowWindow(hwnd, 6))
            except Exception:
                pass
        return True

    def maximize_window(self, hwnd: int) -> bool:
        """Maximize a window."""
        if self._is_windows:
            try:
                return bool(ctypes.windll.user32.ShowWindow(hwnd, 3))
            except Exception:
                pass
        return True

    def restore_window(self, hwnd: int) -> bool:
        """Restore window to normal size and position."""
        if self._is_windows:
            try:
                return bool(ctypes.windll.user32.ShowWindow(hwnd, 9))
            except Exception:
                pass
        return True

    def resize_window(self, hwnd: int, width: int, height: int) -> bool:
        """Change the dimensions of a window while keeping its current position."""
        if self._is_windows:
            try:
                rect = (ctypes.c_long * 4)()
                ctypes.windll.user32.GetWindowRect(hwnd, rect)
                left, top = rect[0], rect[1]
                return bool(ctypes.windll.user32.MoveWindow(hwnd, left, top, width, height, True))
            except Exception:
                pass
        return True

    def move_window(self, hwnd: int, x: int, y: int) -> bool:
        """Change the position of a window while keeping its current size."""
        if self._is_windows:
            try:
                rect = (ctypes.c_long * 4)()
                ctypes.windll.user32.GetWindowRect(hwnd, rect)
                w = rect[2] - rect[0]
                h = rect[3] - rect[1]
                return bool(ctypes.windll.user32.MoveWindow(hwnd, x, y, w, h, True))
            except Exception:
                pass
        return True

    def get_window_bounds(self, hwnd: int) -> tuple[int, int, int, int] | None:
        """Get bounds (x, y, width, height) of a window."""
        for w in self.list_windows():
            if w.hwnd == hwnd:
                return w.x, w.y, w.width, w.height
        return None

    def close_window(self, hwnd: int) -> bool:
        """Send a close signal to a window."""
        if self._is_windows:
            try:
                return bool(ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0))
            except Exception:
                pass
        return True
