"""Registry database for registering and locating agents by capabilities, platforms, and metadata."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseAgent


class AgentRegistry:
    """Manages active references of AION agents and descriptors."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.agent.registry")
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        """Register a base agent in the central registry."""
        agent_id = agent.descriptor.id
        if agent_id in self._agents:
            raise ValueError(f"Agent with ID '{agent_id}' is already registered.")

        self._agents[agent_id] = agent
        self._logger.info(
            "Registered agent '%s' (ID: %s, version: %s)",
            agent.descriptor.name,
            agent_id,
            agent.descriptor.version,
        )

    def unregister(self, agent_id: str) -> BaseAgent | None:
        """Unregister an agent by ID."""
        agent = self._agents.pop(agent_id, None)
        if agent:
            self._logger.info("Unregistered agent ID: %s", agent_id)
        return agent

    def get(self, agent_id: str) -> BaseAgent | None:
        """Retrieve a registered agent instance by ID."""
        return self._agents.get(agent_id)

    def list_agents(self) -> list[BaseAgent]:
        """Get list of all currently registered agents."""
        return list(self._agents.values())

    def find_by_capability(self, capability: str) -> list[BaseAgent]:
        """Locate all agents registered supporting the specified capability."""
        return [
            agent for agent in self._agents.values()
            if capability in agent.descriptor.capabilities
        ]

    def clear(self) -> None:
        """Remove all registered agents from the registry."""
        self._agents.clear()
        self._logger.info("Registry cleared.")
