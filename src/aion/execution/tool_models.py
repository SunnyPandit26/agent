"""Core data models and context definitions for the Universal Tool Execution Framework."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable
from uuid import UUID, uuid4


class ToolExecutionStatus(str, Enum):
    """Execution status outcomes for the universal tools."""

    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    NOT_IMPLEMENTED = "not_implemented"
    PERMISSION_DENIED = "permission_denied"
    INVALID_INPUT = "invalid_input"
    INVALID_OUTPUT = "invalid_output"
    PARTIAL_SUCCESS = "partial_success"
    RESOURCE_LIMIT = "resource_limit"


class ToolExecutionType(str, Enum):
    """How the tool executes under the hood."""

    SYNC = "sync"
    ASYNC = "async"
    BACKGROUND = "background"


class ToolHealthStatus(str, Enum):
    """Health indicator of a tool."""

    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    DEGRADED = "degraded"


class CancellationToken:
    """Thread-safe cancellation indicator allowing custom callbacks."""

    def __init__(self) -> None:
        self._cancelled = False
        self._callbacks: list[Callable[[], Any]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        if self._cancelled:
            return
        self._cancelled = True
        for cb in self._callbacks:
            try:
                cb()
            except Exception:
                pass

    def register(self, callback: Callable[[], Any]) -> None:
        if self._cancelled:
            try:
                callback()
            except Exception:
                pass
        else:
            self._callbacks.append(callback)


@dataclass(frozen=True, slots=True)
class ToolDescriptor:
    """Configuration-driven descriptors for registering a tool."""

    name: str
    description: str
    unique_id: UUID = field(default_factory=uuid4)
    version: str = "1.0.0"
    capabilities: frozenset[str] = field(default_factory=frozenset)
    dependencies: tuple[str, ...] = field(default_factory=tuple)
    permissions: frozenset[str] = field(default_factory=frozenset)
    supported_platforms: frozenset[str] = field(default_factory=frozenset)
    timeout: float = 30.0
    retry_policy: dict[str, Any] = field(
        default_factory=lambda: {"max_retries": 2, "delay_seconds": 0.5}
    )
    priority: int = 100
    execution_type: ToolExecutionType = ToolExecutionType.ASYNC
    health_status: ToolHealthStatus = ToolHealthStatus.HEALTHY
    configuration_schema: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Runtime execution environment injected into every Tool invocation."""

    execution_id: UUID
    request: dict[str, Any]
    cancellation_token: CancellationToken
    logger: logging.Logger
    conversation_context: dict[str, Any] = field(default_factory=dict)
    memory_context: dict[str, Any] = field(default_factory=dict)
    runtime_context: dict[str, Any] = field(default_factory=dict)
    configuration: dict[str, Any] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)
    execution_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Standardized tool output result structure."""

    execution_id: UUID
    tool_id: str
    status: ToolExecutionStatus
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status in (ToolExecutionStatus.SUCCESS, ToolExecutionStatus.PARTIAL_SUCCESS)


@dataclass(slots=True)
class ToolExecutionSession:
    """Tracks task state and children execution details within a session."""

    session_id: UUID
    parent_task: str | None = None
    child_tasks: list[str] = field(default_factory=list)
    start_time: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finish_time: str | None = None
    status: ToolExecutionStatus = ToolExecutionStatus.SUCCESS
    progress: float = 0.0
    errors: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        msg = f"[{datetime.now(timezone.utc).isoformat()}] {message}"
        self.logs.append(msg)
