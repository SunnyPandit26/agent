"""Interaction engine orchestrators (clicking, typing, scrolling, waiting, navigation)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..core.event_bus import Event, EventBus
from ..oscl.manager import OperatingSystemManager
from .locator import UIElement, UIElementLocator, UIQuery, WindowLocator
from .screen import OCRIntegrationLayer, ScreenshotEngine


class ClickEngine:
    """Simulates physical mouse input actions relative to element bounds."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    async def click(self, element: UIElement, button: str = "left") -> None:
        """Move cursor to target element center and trigger button click."""
        x, y, w, h = element.bounds
        cx = x + w // 2
        cy = y + h // 2
        await self._os_manager.move_mouse(cx, cy, smooth=True)
        await self._os_manager.click_mouse(button=button, x=cx, y=cy)

    async def double_click(self, element: UIElement) -> None:
        """Double click the targeted element."""
        x, y, w, h = element.bounds
        cx = x + w // 2
        cy = y + h // 2
        await self._os_manager.move_mouse(cx, cy, smooth=True)
        await self._os_manager.double_click_mouse(x=cx, y=cy)

    async def hover(self, element: UIElement) -> None:
        """Hover cursor over element center coordinate."""
        x, y, w, h = element.bounds
        cx = x + w // 2
        cy = y + h // 2
        await self._os_manager.move_mouse(cx, cy, smooth=True)

    async def drag_and_drop(self, source: UIElement, target: UIElement) -> None:
        """Drag source element bounds and release over target element bounds."""
        sx, sy, sw, sh = source.bounds
        tx, ty, tw, th = target.bounds
        scx, scy = sx + sw // 2, sy + sh // 2
        tcx, tcy = tx + tw // 2, ty + th // 2
        await self._os_manager.drag_mouse(scx, scy, tcx, tcy)


class TypingEngine:
    """Handles keyboard interaction simulation (text entry, shortcuts, clipboard paste)."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    async def type_text(self, text: str) -> None:
        """Type target string keyboard sequence."""
        await self._os_manager.type_keyboard_text(text)

    async def trigger_shortcut(self, keys: list[str]) -> None:
        """Type shortcut key combination sequence."""
        await self._os_manager.shortcut_keyboard(keys)

    async def paste_text(self, text: str) -> None:
        """Write text to clipboard and trigger ctrl+v paste shortcut."""
        await self._os_manager.paste_keyboard_text(text)


class ScrollingEngine:
    """Manages wheel scrolling interactions."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    async def scroll(self, clicks: int) -> None:
        """Scroll vertical view wheel input direction."""
        await self._os_manager.scroll_mouse(clicks)


class WaitingEngine:
    """Implements asynchronous retry polling loops for UI status changes."""

    def __init__(
        self,
        window_locator: WindowLocator,
        element_locator: UIElementLocator,
        ocr_locator: OCRIntegrationLayer,
        screenshot_engine: ScreenshotEngine,
    ) -> None:
        self._window_locator = window_locator
        self._element_locator = element_locator
        self._ocr_locator = ocr_locator
        self._screenshot_engine = screenshot_engine

    async def wait_for_window(self, title: str, timeout: float = 10.0, poll_interval: float = 0.5) -> bool:
        """Block until window with matching title query becomes discoverable."""
        start = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - start < timeout:
            win = self._window_locator.find_window(title=title)
            if win:
                return True
            await asyncio.sleep(poll_interval)
        return False

    async def wait_for_element(
        self,
        hwnd: int,
        query: UIQuery,
        timeout: float = 10.0,
        poll_interval: float = 0.5,
    ) -> UIElement | None:
        """Block until element matching locator query becomes visible."""
        start = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - start < timeout:
            elems = self._element_locator.locate_elements(hwnd, query)
            if elems:
                return elems[0]
            await asyncio.sleep(poll_interval)
        return None


class NavigationEngine:
    """Orchestrates applications launcher and window activation actions."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    async def launch_app(self, name: str, args: list[str] | None = None) -> int | None:
        """Launch app path register configuration."""
        return await self._os_manager.launch_app(name, args)

    async def close_app(self, name: str) -> bool:
        """Terminate application matching name context."""
        return await self._os_manager.close_app(name)

    async def focus_window(self, hwnd: int) -> bool:
        """Focus target window hwnd context."""
        return await self._os_manager.focus_window(hwnd)


class InteractionEngine:
    """Aggregates interaction primitives and publishes events to EventBus."""

    def __init__(
        self,
        os_manager: OperatingSystemManager,
        click_engine: ClickEngine,
        typing_engine: TypingEngine,
        scrolling_engine: ScrollingEngine,
        waiting_engine: WaitingEngine,
        navigation_engine: NavigationEngine,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._os_manager = os_manager
        self.click_engine = click_engine
        self.typing_engine = typing_engine
        self.scrolling_engine = scrolling_engine
        self.waiting_engine = waiting_engine
        self.navigation_engine = navigation_engine
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.ui.interaction")

    async def perform_action(self, action_type: str, target: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute a UI interaction action, wrapping it in start/finish event notification."""
        payload = {"action_type": action_type, "target": str(target), "args": args, "kwargs": kwargs}
        await self._publish_event("InteractionStarted", payload)

        res = None
        try:
            if action_type == "click":
                button = kwargs.get("button", "left")
                await self.click_engine.click(target, button=button)
            elif action_type == "double_click":
                await self.click_engine.double_click(target)
            elif action_type == "hover":
                await self.click_engine.hover(target)
            elif action_type == "drag_and_drop":
                await self.click_engine.drag_and_drop(target, args[0])
            elif action_type == "type":
                await self.typing_engine.type_text(target)
            elif action_type == "shortcut":
                await self.typing_engine.trigger_shortcut(target)
            elif action_type == "paste":
                await self.typing_engine.paste_text(target)
            elif action_type == "scroll":
                await self.scrolling_engine.scroll(target)
            elif action_type == "launch":
                res = await self.navigation_engine.launch_app(target, *args)
            elif action_type == "close":
                res = await self.navigation_engine.close_app(target)
            elif action_type == "focus":
                res = await self.navigation_engine.focus_window(target)
            else:
                raise NotImplementedError(f"Interaction action '{action_type}' not supported.")

            payload["status"] = "success"
            payload["result"] = str(res)
            await self._publish_event("InteractionFinished", payload)
            return res
        except Exception as e:
            payload["status"] = "failed"
            payload["error"] = str(e)
            await self._publish_event("InteractionFinished", payload)
            raise

    async def _publish_event(self, name: str, payload: dict[str, Any]) -> None:
        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name=name,
                    payload=payload,
                    source="ui_interaction_engine",
                )
            )
