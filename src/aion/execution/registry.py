"""Executor registry — maps agent names to AgentExecutor instances."""

from __future__ import annotations

import logging
from typing import Iterator

from .base import BaseAgentExecutor


class ExecutorRegistry:
    """Central lookup table for all registered agent executors.

    Usage::

        registry = ExecutorRegistry()
        registry.register(VisionAgentExecutor())
        executor = registry.get("vision")
    """

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        self._executors: dict[str, BaseAgentExecutor] = {}
        self._logger = logger or logging.getLogger("aion.execution.registry")

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, executor: BaseAgentExecutor) -> None:
        """Register an executor under its declared agent_name."""
        name = executor.agent_name
        if name in self._executors:
            self._logger.warning(
                "Overwriting existing executor for agent '%s'", name
            )
        self._executors[name] = executor
        self._logger.debug("Registered executor for agent '%s'", name)

    def unregister(self, agent_name: str) -> bool:
        """Remove a previously registered executor.  Returns True if removed."""
        removed = self._executors.pop(agent_name, None) is not None
        if removed:
            self._logger.debug("Unregistered executor for agent '%s'", agent_name)
        return removed

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, agent_name: str) -> BaseAgentExecutor | None:
        """Return the executor for *agent_name* or ``None``."""
        return self._executors.get(agent_name)

    def has(self, agent_name: str) -> bool:
        """Return True if an executor exists for *agent_name*."""
        return agent_name in self._executors

    def names(self) -> list[str]:
        """Return all registered agent names."""
        return list(self._executors.keys())

    def __iter__(self) -> Iterator[BaseAgentExecutor]:
        return iter(self._executors.values())

    def __len__(self) -> int:
        return len(self._executors)
