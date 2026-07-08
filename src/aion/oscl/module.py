"""OSCL module factory for AION lifecycle management."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..config.settings import RuntimeSettings
from ..core.event_bus import EventBus
from ..core.module import LifecycleModule, ModuleInfo
from ..execution import ToolManager
from .manager import OperatingSystemManager
from .tools import (
    ClickMouseTool,
    CloseAppTool,
    FocusWindowTool,
    LaunchAppTool,
    ListWindowsTool,
    MoveMouseTool,
    ReadClipboardTool,
    TypeKeyboardTool,
    WriteClipboardTool,
)


@dataclass(slots=True)
class OSCLModule(LifecycleModule):
    """Lifecycle wrapper for the Operating System Control Layer."""

    manager: OperatingSystemManager
    tool_manager: ToolManager | None = None
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(
            name="oscl",
            version="0.1.0",
            description="AION Operating System Control Layer",
        )
    )
    _running: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        self._running = True
        if self.tool_manager:
            import asyncio
            try:
                # Schedule registration if loop is running
                loop = asyncio.get_running_loop()
                loop.create_task(self._register_tools())
            except RuntimeError:
                # Fallback if no loop is active (e.g. some synchronous tests)
                pass

    def stop(self) -> None:
        self._running = False

    def status(self) -> str:
        return "running" if self._running else "stopped"

    async def _register_tools(self) -> None:
        """Register OS tools to the tool manager."""
        if not self.tool_manager:
            return
        await self.tool_manager.registry.register(MoveMouseTool(self.manager))
        await self.tool_manager.registry.register(ClickMouseTool(self.manager))
        await self.tool_manager.registry.register(TypeKeyboardTool(self.manager))
        await self.tool_manager.registry.register(ReadClipboardTool(self.manager))
        await self.tool_manager.registry.register(WriteClipboardTool(self.manager))
        await self.tool_manager.registry.register(LaunchAppTool(self.manager))
        await self.tool_manager.registry.register(CloseAppTool(self.manager))
        await self.tool_manager.registry.register(ListWindowsTool(self.manager))
        await self.tool_manager.registry.register(FocusWindowTool(self.manager))


def build_oscl_module(
    *,
    settings: RuntimeSettings,
    event_bus: EventBus,
    tool_manager: ToolManager | None = None,
    logger: logging.Logger | None = None,
    ai_runtime: Any = None,
) -> OSCLModule:
    """Build and bootstrap the OSCL lifecycle module and register its tool suite."""
    manager = OperatingSystemManager(event_bus=event_bus, logger=logger)
    if ai_runtime is not None:
        ai_runtime._os_manager = manager
    return OSCLModule(manager=manager, tool_manager=tool_manager)
