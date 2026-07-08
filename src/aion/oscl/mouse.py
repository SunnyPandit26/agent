"""Mouse movement, coordinate, click, and interaction manager for OSCL."""

from __future__ import annotations

import asyncio
import ctypes
import sys
import time


class MouseManager:
    """Controls mouse cursor position, clicks, drags, drops, and scrolling."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"
        # Local mock tracking
        self._x = 0
        self._y = 0

    def get_position(self) -> tuple[int, int]:
        """Get the current cursor coordinates."""
        if self._is_windows:
            try:

                class POINT(ctypes.Structure):
                    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

                pt = POINT()
                if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                    self._x, self._y = pt.x, pt.y
            except Exception:
                pass
        return self._x, self._y

    def move_to(self, x: int, y: int) -> None:
        """Instantly move mouse cursor to target coordinates."""
        self._x = x
        self._y = y
        if self._is_windows:
            try:
                ctypes.windll.user32.SetCursorPos(x, y)
            except Exception:
                pass

    async def move_to_smooth(self, x: int, y: int, duration_seconds: float = 0.1) -> None:
        """Smoothly move mouse cursor to target coordinates over duration."""
        start_x, start_y = self.get_position()
        if duration_seconds <= 0:
            self.move_to(x, y)
            return

        steps = max(1, int(duration_seconds * 100))
        sleep_time = duration_seconds / steps

        for i in range(1, steps + 1):
            t = i / steps
            curr_x = int(start_x + (x - start_x) * t)
            curr_y = int(start_y + (y - start_y) * t)
            self.move_to(curr_x, curr_y)
            await asyncio.sleep(sleep_time)

    def click(self, button: str = "left") -> None:
        """Execute a mouse click."""
        if not self._is_windows:
            return

        try:
            btn = button.lower()
            if btn == "left":
                ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
                time.sleep(0.01)
                ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
            elif btn == "right":
                ctypes.windll.user32.mouse_event(0x0008, 0, 0, 0, 0)
                time.sleep(0.01)
                ctypes.windll.user32.mouse_event(0x0010, 0, 0, 0, 0)
            elif btn == "middle":
                ctypes.windll.user32.mouse_event(0x0020, 0, 0, 0, 0)
                time.sleep(0.01)
                ctypes.windll.user32.mouse_event(0x0040, 0, 0, 0, 0)
        except Exception:
            pass

    def double_click(self) -> None:
        """Execute a double click."""
        self.click("left")
        time.sleep(0.05)
        self.click("left")

    def scroll(self, clicks: int) -> None:
        """Scroll vertically (positive values scroll up, negative values scroll down)."""
        if not self._is_windows:
            return
        try:
            ctypes.windll.user32.mouse_event(0x0800, 0, 0, clicks * 120, 0)
        except Exception:
            pass

    async def drag(self, x: int, y: int, duration_seconds: float = 0.1) -> None:
        """Press mouse button, drag to target coordinates, but do NOT release."""
        if self._is_windows:
            try:
                ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
                time.sleep(0.01)
            except Exception:
                pass
        await self.move_to_smooth(x, y, duration_seconds)

    def drop(self) -> None:
        """Release the mouse button to complete a drag-and-drop interaction."""
        if self._is_windows:
            try:
                ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
            except Exception:
                pass
