"""UI Automation lifecycle module factory for AION runtime."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..config.settings import RuntimeSettings
from ..core.event_bus import EventBus
from ..core.module import LifecycleModule, ModuleInfo
from ..execution import ToolManager
from ..oscl.manager import OperatingSystemManager
from .manager import UIAutomationManager
from .tools import (
    UIClickTool,
    UIFindElementTool,
    UIFocusWindowTool,
    UILaunchAppTool,
    UIScreenshotTool,
    UIScrollTool,
    UITypeTool,
)


@dataclass(slots=True)
class UIAutomationModule(LifecycleModule):
    """Lifecycle wrapper for the Universal UI Automation Layer."""

    manager: UIAutomationManager
    tool_manager: ToolManager | None = None
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(
            name="ui",
            version="0.1.0",
            description="AION Universal UI Automation Layer",
        )
    )
    _running: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        self._running = True
        # Track initial state
        self.manager.state_tracker.capture_snapshot()

        if self.tool_manager:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._register_tools())
            except RuntimeError:
                pass

    def stop(self) -> None:
        self._running = False

    def status(self) -> str:
        return "running" if self._running else "stopped"

    async def _register_tools(self) -> None:
        """Register UI tools with the tool manager registry."""
        if not self.tool_manager:
            return

        await self.tool_manager.registry.register(UIFindElementTool(self.manager))
        await self.tool_manager.registry.register(UIClickTool(self.manager))
        await self.tool_manager.registry.register(UITypeTool(self.manager))
        await self.tool_manager.registry.register(UIScrollTool(self.manager))
        await self.tool_manager.registry.register(UILaunchAppTool(self.manager))
        await self.tool_manager.registry.register(UIFocusWindowTool(self.manager))
        await self.tool_manager.registry.register(UIScreenshotTool(self.manager))


def build_ui_module(
    *,
    settings: RuntimeSettings,
    event_bus: EventBus,
    os_manager: OperatingSystemManager,
    tool_manager: ToolManager | None = None,
    logger: logging.Logger | None = None,
    ai_runtime: Any = None,
) -> UIAutomationModule:
    """Build and bootstrap the UI automation module and register its tool suite."""
    manager = UIAutomationManager(os_manager=os_manager, event_bus=event_bus, logger=logger)
    if ai_runtime is not None:
        ai_runtime._ui_manager = manager

    return UIAutomationModule(manager=manager, tool_manager=tool_manager)
