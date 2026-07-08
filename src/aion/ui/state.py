"""UI state tracking and window history snapshot coordination."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..core.event_bus import Event, EventBus
from ..oscl.manager import OperatingSystemManager
from ..oscl.window import WindowInfo


@dataclass(slots=True)
class UIStateSnapshot:
    """Represents a frozen diagnostic coordinate state capture of the active desktop."""

    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    focused_window: WindowInfo | None = None
    window_list: list[WindowInfo] = field(default_factory=list)
    clipboard_preview: str = ""
    extra_metadata: dict[str, Any] = field(default_factory=dict)


class UIStateTracker:
    """Monitors live foreground transitions, window status updates, and caches histories."""

    def __init__(
        self,
        os_manager: OperatingSystemManager,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._os_manager = os_manager
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.ui.state_tracker")

        self._history: list[UIStateSnapshot] = []
        self._last_hwnd: int | None = None

    def capture_snapshot(self) -> UIStateSnapshot:
        """Construct a live diagnostic UIStateSnapshot coordinate capture."""
        focused = self._os_manager.window_manager.get_active_window()
        windows = self._os_manager.window_manager.list_windows()
        clip = self._os_manager.clipboard_manager.read_text()

        snap = UIStateSnapshot(
            focused_window=focused,
            window_list=windows,
            clipboard_preview=clip[:60],
        )

        self._history.append(snap)
        if len(self._history) > 50:
            self._history.pop(0)

        # Trigger event if focused window changed
        current_hwnd = focused.hwnd if focused else None
        if current_hwnd != self._last_hwnd:
            self._last_hwnd = current_hwnd
            if self._event_bus:
                import asyncio
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(
                        self._event_bus.publish(
                            Event(
                                name="WindowFocused",
                                payload={
                                    "hwnd": current_hwnd,
                                    "title": focused.title if focused else "",
                                    "pid": focused.pid if focused else 0,
                                },
                                source="ui_state_tracker",
                            )
                        )
                    )
                except RuntimeError:
                    # No event loop running
                    pass

        return snap

    def get_last_snapshot(self) -> UIStateSnapshot | None:
        """Retrieve most recently saved UIStateSnapshot trace, if any."""
        return self._history[-1] if self._history else None

    def get_history(self) -> list[UIStateSnapshot]:
        """Get the full tracked UI state history list."""
        return list(self._history)
