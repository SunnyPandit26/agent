"""Capability validator — checks an agent executor can satisfy required caps."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID

from .models import ExecutionResult, ExecutionStatus


@dataclass(slots=True)
class CapabilityValidator:
    """Validate that an executor's declared capabilities match what a task needs.

    Each executor may advertise a set of capabilities it provides.  The
    validator checks that every required capability is present before allowing
    execution to proceed.

    If the *executor_capabilities* argument is omitted during registration
    (e.g. for simple executors), all tasks are allowed through.
    """

    _registry: dict[str, frozenset[str]] = field(default_factory=dict)
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.execution.capability")
    )

    def declare(self, agent_name: str, capabilities: frozenset[str]) -> None:
        """Declare the capabilities provided by *agent_name*."""
        self._registry[agent_name] = capabilities
        self._logger.debug(
            "Agent '%s' declared capabilities: %s", agent_name, capabilities
        )

    def validate(
        self,
        agent_name: str,
        required: frozenset[str],
        task_id: UUID,
    ) -> ExecutionResult | None:
        """Return a PERMISSION_DENIED result if validation fails, else None.

        If no capabilities are declared for the agent, validation passes
        (open by default — executors that have nothing to protect don't need
        to declare anything).
        """
        if not required:
            return None  # nothing required → always passes

        provided = self._registry.get(agent_name)
        if provided is None:
            return None  # no declarations → open

        missing = required - provided
        if missing:
            msg = (
                f"Agent '{agent_name}' lacks required capabilities: "
                f"{', '.join(sorted(missing))}."
            )
            self._logger.warning(msg)
            return ExecutionResult(
                task_id=task_id,
                agent=agent_name,
                status=ExecutionStatus.PERMISSION_DENIED,
                output=msg,
                error=msg,
            )
        return None
