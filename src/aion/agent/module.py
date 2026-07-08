"""Agent module lifecycle orchestration bootstrap for AION runtime."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..config.settings import RuntimeSettings
from ..core.event_bus import EventBus
from ..core.module import LifecycleModule, ModuleInfo
from .manager import AgentManager
from .registry import AgentRegistry


@dataclass(slots=True)
class AgentModule(LifecycleModule):
    """Lifecycle module managing the Universal Agent Framework infrastructure."""

    registry: AgentRegistry
    manager: AgentManager
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(
            name="agent_framework",
            version="0.1.0",
            description="AION Universal Agent Framework Core",
        )
    )
    _running: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False
        self.registry.clear()

    def status(self) -> str:
        return "running" if self._running else "stopped"


def build_agent_module(
    *,
    settings: RuntimeSettings,
    event_bus: EventBus,
    logger: logging.Logger | None = None,
) -> AgentModule:
    """Build and bootstrap the agent framework lifecycle module."""
    registry = AgentRegistry(logger=logger)
    manager = AgentManager(registry=registry, event_bus=event_bus, logger=logger)
    return AgentModule(registry=registry, manager=manager)
