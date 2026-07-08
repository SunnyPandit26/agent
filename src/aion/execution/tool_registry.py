"""Central registry for discovering, registering, and retrieving tools."""

from __future__ import annotations

import logging
from typing import Iterator
from uuid import UUID

from ..core.event_bus import Event, EventBus
from .tool_base import Tool


class ToolRegistry:
    """Discovers, manages, and exposes tools to the universal execution pipeline."""

    def __init__(self, event_bus: EventBus | None = None, logger: logging.Logger | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.execution.tool_registry")

    async def register(self, tool: Tool) -> None:
        """Register a tool instance under its descriptor name."""
        name = tool.descriptor.name
        if name in self._tools:
            self._logger.warning("Overwriting tool registration for name: %s", name)

        self._tools[name] = tool
        self._logger.info("Successfully registered tool '%s' (v%s)", name, tool.descriptor.version)

        if self._event_bus is not None:
            event = Event(
                name="ToolRegistered",
                payload={
                    "tool_id": str(tool.descriptor.unique_id),
                    "name": name,
                    "version": tool.descriptor.version,
                    "capabilities": list(tool.descriptor.capabilities),
                    "permissions": list(tool.descriptor.permissions),
                },
                source="tool_registry",
            )
            await self._event_bus.publish(event)

    def unregister(self, name: str) -> Tool | None:
        """Remove a tool registration."""
        tool = self._tools.pop(name, None)
        if tool:
            self._logger.info("Unregistered tool: %s", name)
        return tool

    def get(self, name: str) -> Tool | None:
        """Retrieve a tool by name."""
        return self._tools.get(name)

    def get_by_id(self, unique_id: UUID | str) -> Tool | None:
        """Retrieve a tool by its unique UUID."""
        str_id = str(unique_id)
        for tool in self._tools.values():
            if str(tool.descriptor.unique_id) == str_id:
                return tool
        return None

    def has(self, name: str) -> bool:
        """Check if a tool name is registered."""
        return name in self._tools

    def list_tools(self) -> list[Tool]:
        """Return a list of all registered tools."""
        return list(self._tools.values())

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
