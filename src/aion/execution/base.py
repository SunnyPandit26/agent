"""Agent executor base class and Protocol for the AION Execution Framework."""

from __future__ import annotations

import abc
import logging
from typing import ClassVar, Protocol, runtime_checkable

from .models import ExecutionContext, ExecutionResult


# ---------------------------------------------------------------------------
# Protocol (structural typing — any class with execute() qualifies)
# ---------------------------------------------------------------------------


@runtime_checkable
class AgentExecutor(Protocol):
    """Structural protocol every executor must satisfy.

    Using a Protocol (not ABC) allows existing module services to be wrapped
    without requiring inheritance, keeping the existing architecture intact.
    """

    #: The agent name this executor handles (e.g. ``"vision"``, ``"coding"``).
    agent_name: ClassVar[str]

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        """Execute the task described in *context* and return a result."""
        ...

    def can_handle(self, agent: str) -> bool:
        """Return True if this executor handles the given agent name."""
        ...


# ---------------------------------------------------------------------------
# Abstract base (optional convenience — executors may use this or the Protocol)
# ---------------------------------------------------------------------------


class BaseAgentExecutor(abc.ABC):
    """Convenience base that provides logging and default can_handle."""

    agent_name: ClassVar[str] = "base"

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger(
            f"aion.execution.{self.agent_name}"
        )

    def can_handle(self, agent: str) -> bool:
        return agent == self.agent_name

    @abc.abstractmethod
    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        """Subclasses must implement real execution logic."""
