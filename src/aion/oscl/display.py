"""Display, Monitor, and Screen geometry manager for OSCL."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    """Represents a display monitor and its geometry bounds."""

    name: str
    is_primary: bool
    x: int
    y: int
    width: int
    height: int


class DisplayManager:
    """Query display configurations, multiple monitors, scaling, and resolutions."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"

    def list_monitors(self) -> list[MonitorInfo]:
        """List all monitors currently connected to the system."""
        monitors: list[MonitorInfo] = []

        if self._is_windows:
            try:
                # Define callback signature for EnumDisplayMonitors
                MonitorEnumProc = ctypes.WINFUNCTYPE(
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_long * 4),
                    ctypes.c_void_p,
                )

                def callback(hMonitor, hdcMonitor, lprcMonitor, dwData):
                    rect = lprcMonitor.contents
                    left, top, right, bottom = rect[0], rect[1], rect[2], rect[3]
                    w = right - left
                    h = bottom - top

                    # dwFlags = 1 means MONITORINFOF_PRIMARY
                    class MONITORINFO(ctypes.Structure):
                        _fields_ = [
                            ("cbSize", ctypes.c_ulong),
                            ("rcMonitor", ctypes.c_long * 4),
                            ("rcWork", ctypes.c_long * 4),
                            ("dwFlags", ctypes.c_ulong),
                        ]

                    info = MONITORINFO()
                    info.cbSize = ctypes.sizeof(MONITORINFO)
                    if ctypes.windll.user32.GetMonitorInfoW(hMonitor, ctypes.byref(info)):
                        is_primary = bool(info.dwFlags & 1)
                    else:
                        is_primary = False

                    monitors.append(
                        MonitorInfo(
                            name=f"Monitor_{len(monitors)}",
                            is_primary=is_primary,
                            x=left,
                            y=top,
                            width=w,
                            height=h,
                        )
                    )
                    return 1

                proc = MonitorEnumProc(callback)
                ctypes.windll.user32.EnumDisplayMonitors(None, None, proc, None)
            except Exception:
                pass

        # Fallback if not Windows or if enumeration failed
        if not monitors:
            monitors.append(MonitorInfo(name="Primary", is_primary=True, x=0, y=0, width=1920, height=1080))

        return monitors

    def get_primary_monitor(self) -> MonitorInfo:
        """Get the primary monitor information."""
        for m in self.list_monitors():
            if m.is_primary:
                return m
        return MonitorInfo(name="Primary", is_primary=True, x=0, y=0, width=1920, height=1080)

    def get_virtual_desktop_bounds(self) -> tuple[int, int, int, int]:
        """Get the global bounds of the virtual desktop workspace (min_x, min_y, max_x, max_y)."""
        monitors = self.list_monitors()
        if not monitors:
            return 0, 0, 1920, 1080
        min_x = min(m.x for m in monitors)
        min_y = min(m.y for m in monitors)
        max_x = max(m.x + m.width for m in monitors)
        max_y = max(m.y + m.height for m in monitors)
        return min_x, min_y, max_x, max_y

    def get_scaling_factor(self) -> float:
        """Estimate display scaling factor."""
        return 1.0
