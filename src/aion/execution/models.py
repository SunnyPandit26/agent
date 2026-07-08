"""Core data models for the AION Agent Execution Framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


class ExecutionStatus(str, Enum):
    """Outcome status of an agent execution attempt."""

    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NOT_IMPLEMENTED = "not_implemented"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExecutionTask:
    """A single unit of work dispatched to an agent executor.

    Derived from a :class:`~aion.brain.models.BrainTask`; carries enough
    context for an executor to act without needing the full brain pipeline.
    """

    task_id: UUID = field(default_factory=uuid4)
    description: str = ""
    agent: str = ""
    intent: str = ""
    raw_request: str = ""
    conversation_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_long_running: bool = False
    retryable: bool = True


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Runtime context injected into every executor call.

    Provides access to shared infrastructure (memory, event-bus) without
    coupling executors to the full application container.
    """

    task: ExecutionTask
    capabilities: frozenset[str] = field(default_factory=frozenset)
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_delay_seconds: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Structured outcome of a single agent execution attempt."""

    task_id: UUID
    agent: str
    status: ExecutionStatus
    output: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    duration_ms: float = 0.0
    retries_used: int = 0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # ------------------------------------------------------------------
    # Convenience factories
    # ------------------------------------------------------------------

    @classmethod
    def success(
        cls,
        *,
        task_id: UUID,
        agent: str,
        output: str,
        data: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        retries_used: int = 0,
    ) -> "ExecutionResult":
        return cls(
            task_id=task_id,
            agent=agent,
            status=ExecutionStatus.SUCCESS,
            output=output,
            data=data or {},
            duration_ms=duration_ms,
            retries_used=retries_used,
        )

    @classmethod
    def not_implemented(
        cls, *, task_id: UUID, agent: str, reason: str = ""
    ) -> "ExecutionResult":
        msg = reason or f"Agent '{agent}' has not yet implemented this capability."
        return cls(
            task_id=task_id,
            agent=agent,
            status=ExecutionStatus.NOT_IMPLEMENTED,
            output=msg,
            error=msg,
        )

    @classmethod
    def failed(
        cls,
        *,
        task_id: UUID,
        agent: str,
        error: str,
        duration_ms: float = 0.0,
        retries_used: int = 0,
    ) -> "ExecutionResult":
        return cls(
            task_id=task_id,
            agent=agent,
            status=ExecutionStatus.FAILED,
            output=error,
            error=error,
            duration_ms=duration_ms,
            retries_used=retries_used,
        )

    @classmethod
    def timeout(
        cls, *, task_id: UUID, agent: str, timeout_seconds: float
    ) -> "ExecutionResult":
        msg = f"Execution timed out after {timeout_seconds:.1f}s."
        return cls(
            task_id=task_id,
            agent=agent,
            status=ExecutionStatus.TIMEOUT,
            output=msg,
            error=msg,
        )

    @classmethod
    def cancelled(cls, *, task_id: UUID, agent: str) -> "ExecutionResult":
        return cls(
            task_id=task_id,
            agent=agent,
            status=ExecutionStatus.CANCELLED,
            output="Execution was cancelled.",
            error="Execution was cancelled.",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def succeeded(self) -> bool:
        return self.status == ExecutionStatus.SUCCESS

    @property
    def is_terminal_failure(self) -> bool:
        """True when the result represents a failure that cannot be retried."""
        return self.status in (
            ExecutionStatus.PERMISSION_DENIED,
            ExecutionStatus.NOT_IMPLEMENTED,
            ExecutionStatus.CANCELLED,
        )
