"""Operating System Control Layer (OSCL) Manager orchestration class."""

from __future__ import annotations

import logging
from typing import Any

from ..core.event_bus import Event, EventBus
from .accessibility import AccessibilityManager
from .application import ApplicationManager
from .clipboard import ClipboardManager
from .dispatcher import InputDispatcher
from .display import DisplayManager
from .focus import FocusManager
from .keyboard import KeyboardManager
from .mouse import MouseManager
from .permissions import PermissionManager
from .process import ProcessManager
from .safety import SafetyPolicy
from .window import WindowManager


class OperatingSystemManager:
    """Universal facade orchestrating keyboard, mouse, windows, displays, permissions, and dispatchers."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        safety_policy: SafetyPolicy | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._logger = logger or logging.getLogger("aion.oscl.manager")
        self._event_bus = event_bus

        # Setup Core Managers
        self.safety_policy = safety_policy or SafetyPolicy()
        self.permission_manager = PermissionManager(logger=self._logger)

        self.display_manager = DisplayManager()
        self.process_manager = ProcessManager()
        self.clipboard_manager = ClipboardManager()

        self.application_manager = ApplicationManager(process_manager=self.process_manager)
        self.window_manager = WindowManager()
        self.mouse_manager = MouseManager()
        self.keyboard_manager = KeyboardManager(clipboard_manager=self.clipboard_manager)

        self.focus_manager = FocusManager(
            window_manager=self.window_manager,
            process_manager=self.process_manager,
        )
        self.accessibility_manager = AccessibilityManager()

        # Setup Central Dispatcher
        self.dispatcher = InputDispatcher(
            event_bus=self._event_bus,
            permission_manager=self.permission_manager,
            safety_policy=self.safety_policy,
            logger=self._logger,
        )

    async def move_mouse(self, x: int, y: int, smooth: bool = True) -> None:
        """Move cursor coordinates with safety & event dispatching."""
        payload = {"x": x, "y": y, "smooth": smooth}

        async def action():
            if smooth:
                await self.mouse_manager.move_to_smooth(x, y)
            else:
                self.mouse_manager.move_to(x, y)

        await self.dispatcher.dispatch("MouseMoved", "mouse_click", payload, action)

    async def click_mouse(self, button: str = "left", x: int | None = None, y: int | None = None) -> None:
        """Click mouse button with coordinates, safety & event dispatching."""
        if x is not None and y is not None:
            await self.move_mouse(x, y, smooth=True)

        payload = {"button": button, "x": x, "y": y, "click_type": "single"}

        def action():
            self.mouse_manager.click(button)

        await self.dispatcher.dispatch("MouseClicked", "mouse_click", payload, action)

    async def double_click_mouse(self, x: int | None = None, y: int | None = None) -> None:
        """Double click mouse button with coordinates, safety & event dispatching."""
        if x is not None and y is not None:
            await self.move_mouse(x, y, smooth=True)

        payload = {"button": "left", "x": x, "y": y, "click_type": "double"}

        def action():
            self.mouse_manager.double_click()

        await self.dispatcher.dispatch("MouseClicked", "mouse_click", payload, action)

    async def drag_mouse(self, start_x: int, start_y: int, end_x: int, end_y: int) -> None:
        """Drag and drop mouse action with safety & event dispatching."""
        payload = {"start_x": start_x, "start_y": start_y, "end_x": end_x, "end_y": end_y}

        async def action():
            self.mouse_manager.move_to(start_x, start_y)
            await self.mouse_manager.drag(end_x, end_y)
            self.mouse_manager.drop()

        await self.dispatcher.dispatch("MouseClicked", "mouse_click", payload, action)

    async def scroll_mouse(self, clicks: int) -> None:
        """Scroll mouse wheel with safety & event dispatching."""
        payload = {"clicks": clicks}

        def action():
            self.mouse_manager.scroll(clicks)

        await self.dispatcher.dispatch("MouseClicked", "mouse_click", payload, action)

    async def press_keyboard_key(self, key: str) -> None:
        """Press keyboard key with safety & event dispatching."""
        payload = {"key": key, "event_type": "press"}

        def action():
            self.keyboard_manager.press_key(key)

        await self.dispatcher.dispatch("KeyboardPressed", "keyboard_input", payload, action)

    async def release_keyboard_key(self, key: str) -> None:
        """Release keyboard key with safety & event dispatching."""
        payload = {"key": key, "event_type": "release"}

        def action():
            self.keyboard_manager.release_key(key)

        await self.dispatcher.dispatch("KeyboardPressed", "keyboard_input", payload, action)

    async def type_keyboard_text(self, text: str) -> None:
        """Type text string with safety & event dispatching."""
        payload = {"text": text, "event_type": "type"}

        def action():
            self.keyboard_manager.type_text(text)

        await self.dispatcher.dispatch("KeyboardPressed", "keyboard_input", payload, action)

    async def shortcut_keyboard(self, keys: list[str]) -> None:
        """Type shortcut combination with safety & event dispatching."""
        payload = {"keys": keys, "event_type": "shortcut"}

        def action():
            self.keyboard_manager.shortcut(keys)

        await self.dispatcher.dispatch("KeyboardPressed", "keyboard_input", payload, action)

    async def paste_keyboard_text(self, text: str) -> None:
        """Paste text via clipboard with safety & event dispatching."""
        payload = {"text": text, "event_type": "paste"}

        def action():
            self.keyboard_manager.clipboard_paste(text)

        await self.dispatcher.dispatch("KeyboardPressed", "keyboard_input", payload, action)

    async def read_system_clipboard(self) -> str:
        """Read clipboard content with safety & event dispatching."""
        payload = {"action": "read"}

        def action():
            return self.clipboard_manager.read_text()

        return await self.dispatcher.dispatch("ClipboardChanged", "read_clipboard", payload, action)

    async def write_system_clipboard(self, text: str) -> None:
        """Write clipboard content with safety & event dispatching."""
        payload = {"action": "write", "preview": text[:50]}

        def action():
            self.clipboard_manager.write_text(text)

        await self.dispatcher.dispatch("ClipboardChanged", "write_clipboard", payload, action)

    async def clear_system_clipboard(self) -> None:
        """Clear clipboard content with safety & event dispatching."""
        payload = {"action": "clear"}

        def action():
            self.clipboard_manager.clear()

        await self.dispatcher.dispatch("ClipboardChanged", "write_clipboard", payload, action)

    async def focus_window(self, hwnd: int) -> bool:
        """Set window focus with safety & event dispatching."""
        title = ""
        for w in self.window_manager.list_windows():
            if w.hwnd == hwnd:
                title = w.title
                break
        payload = {"hwnd": hwnd, "title": title}

        def action():
            return self.window_manager.focus_window(hwnd)

        return await self.dispatcher.dispatch("WindowFocused", "mouse_click", payload, action)

    async def move_window(self, hwnd: int, x: int, y: int) -> bool:
        """Move window coordinates with safety & event dispatching."""
        payload = {"hwnd": hwnd, "x": x, "y": y}

        def action():
            return self.window_manager.move_window(hwnd, x, y)

        return await self.dispatcher.dispatch("WindowMoved", "mouse_click", payload, action)

    async def launch_app(self, app_name: str, args: list[str] | None = None) -> int | None:
        """Launch application with safety & event dispatching."""
        payload = {"app_name": app_name, "args": args}

        def action():
            return self.application_manager.launch_application(app_name, args)

        pid = await self.dispatcher.dispatch("ApplicationLaunched", "launch_application", payload, action)

        if pid and self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="ProcessStarted",
                    payload={"process_name": app_name, "pid": pid},
                    source="oscl_dispatcher",
                )
            )
        return pid

    async def close_app(self, app_name: str) -> bool:
        """Close application with safety & event dispatching."""
        payload = {"app_name": app_name}

        def action():
            return self.application_manager.close_application(app_name)

        success = await self.dispatcher.dispatch("ApplicationClosed", "close_application", payload, action)

        if success and self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="ProcessStopped",
                    payload={"process_name": app_name},
                    source="oscl_dispatcher",
                )
            )
        return success

    async def kill_proc(self, pid: int) -> bool:
        """Kill system process with safety & event dispatching."""
        payload = {"pid": pid}

        def action():
            return self.process_manager.kill_process(pid)

        success = await self.dispatcher.dispatch("ProcessStopped", "kill_process", payload, action)
        return success

    def get_diagnostics(self) -> dict[str, Any]:
        """Compile live OSCL diagnostic metrics and state details."""
        pos = self.mouse_manager.get_position()
        focused = self.focus_manager.get_input_ownership_details()
        monitors = self.display_manager.list_monitors()
        clipboard_val = self.clipboard_manager.read_text()

        running_apps = []
        for name in self.application_manager.get_registered_applications():
            if self.application_manager.is_running(name):
                running_apps.append(name)

        return {
            "mouse_position": {"x": pos[0], "y": pos[1]},
            "focused_state": focused,
            "running_registered_applications": running_apps,
            "clipboard_preview": clipboard_val[:40] if clipboard_val else "",
            "display_monitors": [
                {
                    "name": m.name,
                    "is_primary": m.is_primary,
                    "resolution": f"{m.width}x{m.height}",
                    "bounds": {"x": m.x, "y": m.y},
                }
                for m in monitors
            ],
            "safety_mode": {
                "dry_run": self.safety_policy.dry_run,
                "simulation": self.safety_policy.simulation,
            },
        }
