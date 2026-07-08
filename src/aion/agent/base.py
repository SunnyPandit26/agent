"""Core data structures and base interfaces for the AION Universal Agent Framework."""

from __future__ import annotations

import abc
import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from ..core.event_bus import Event, EventBus
from ..memory.store import JsonMemoryStore
from ..ai_runtime.manager import AIRuntime
from ..execution.models import ExecutionContext


class AgentState(str, Enum):
    """Lifecycle states of an AION agent."""

    UNINITIALIZED = "uninitialized"
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class AgentDescriptor:
    """Registration and capabilities description of an agent."""

    id: str
    name: str
    capabilities: frozenset[str]
    priority: int = 100
    dependencies: list[str] = field(default_factory=list)
    permissions: frozenset[str] = field(default_factory=frozenset)
    supported_platforms: list[str] = field(default_factory=lambda: ["win32", "linux", "darwin"])
    version: str = "0.1.0"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentContext:
    """Context block injected into an agent's execution lifecycle."""

    user_request: str
    conversation: dict[str, Any] = field(default_factory=dict)
    memory: JsonMemoryStore | None = None
    planner_output: dict[str, Any] = field(default_factory=dict)
    execution_context: ExecutionContext | None = None
    configuration: dict[str, Any] = field(default_factory=dict)
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("aion.agent"))
    runtime: AIRuntime | None = None


@dataclass(slots=True)
class AgentSession:
    """Historical record and runtime tracking of an agent's execution run."""

    session_id: UUID = field(default_factory=uuid4)
    parent_session_id: UUID | None = None
    child_session_ids: list[UUID] = field(default_factory=list)
    agent_id: str = ""
    state: AgentState = AgentState.UNINITIALIZED
    retries: int = 0
    failures: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True, slots=True)
class AgentTelemetry:
    """Telemetry counters recorded during execution."""

    execution_time_ms: float
    cpu_percent: float
    ram_mb: float
    retries: int
    failures: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class BaseAgent(abc.ABC):
    """The universal base class that every intelligent AION agent inherits from."""

    def __init__(
        self,
        descriptor: AgentDescriptor,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.descriptor = descriptor
        self.event_bus = event_bus
        self.logger = logger or logging.getLogger(f"aion.agent.{descriptor.id}")
        self._state = AgentState.UNINITIALIZED
        self._session: AgentSession | None = None
        self._context: AgentContext | None = None
        self._lock = asyncio.Lock()

    @property
    def state(self) -> AgentState:
        """Get the current state of the agent."""
        return self._state

    @property
    def active_session(self) -> AgentSession | None:
        """Get the current active session, if any."""
        return self._session

    async def _transition_to(self, new_state: AgentState) -> None:
        """Transition state and broadcast state-change event."""
        old_state = self._state
        self._state = new_state
        if self._session:
            self._session.state = new_state
            self._session.updated_at = datetime.now(timezone.utc)
            self._session.history.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "state_transition",
                "from": old_state.value,
                "to": new_state.value,
            })

        if self.event_bus:
            await self.event_bus.publish(
                Event(
                    name="AgentStateChanged",
                    payload={
                        "agent_id": self.descriptor.id,
                        "old_state": old_state.value,
                        "new_state": new_state.value,
                        "session_id": str(self._session.session_id) if self._session else None,
                    },
                    source=f"agent.{self.descriptor.id}",
                )
            )

    async def initialize(self, context: AgentContext) -> None:
        """Bootstrap the agent and inject core configurations."""
        async with self._lock:
            if self._state != AgentState.UNINITIALIZED:
                raise RuntimeError(f"Cannot initialize agent from state {self._state}")

            self._context = context
            if self._session is None:
                self._session = AgentSession(agent_id=self.descriptor.id, state=AgentState.UNINITIALIZED)
            await self._on_initialize()
            await self._transition_to(AgentState.READY)

    async def prepare(self) -> None:
        """Pre-fetch resources, memory segments, or verify configurations."""
        async with self._lock:
            if self._state != AgentState.READY:
                raise RuntimeError(f"Agent must be in READY state to prepare, currently {self._state}")
            await self._on_prepare()

    async def execute(self, context: AgentContext) -> Any:
        """Run the core business logic of the agent."""
        # Auto-initialize if not done yet
        if self._state == AgentState.UNINITIALIZED:
            await self.initialize(context)

        async with self._lock:
            if self._state not in (AgentState.READY, AgentState.PAUSED):
                raise RuntimeError(f"Agent cannot execute from state {self._state}")

            await self._transition_to(AgentState.RUNNING)

        t0 = time.perf_counter()
        if self.event_bus:
            await self.event_bus.publish(
                Event(
                    name="AgentExecutionStarted",
                    payload={
                        "agent_id": self.descriptor.id,
                        "session_id": str(self._session.session_id) if self._session else None,
                    },
                    source=f"agent.{self.descriptor.id}",
                )
            )

        try:
            res = await self._on_execute()
            async with self._lock:
                await self._transition_to(AgentState.COMPLETED)
            status = "success"
            return res
        except Exception as exc:
            async with self._lock:
                if self._session:
                    self._session.failures += 1
                await self._transition_to(AgentState.FAILED)
            status = "failed"
            raise exc
        finally:
            duration_ms = (time.perf_counter() - t0) * 1000
            # Retrieve CPU and Memory telemetry
            cpu = 0.0
            ram = 0.0
            try:
                import psutil
                process = psutil.Process(os.getpid())
                cpu = process.cpu_percent(interval=None)
                ram = process.memory_info().rss / (1024 * 1024)
            except Exception:
                pass

            telemetry = AgentTelemetry(
                execution_time_ms=duration_ms,
                cpu_percent=cpu,
                ram_mb=ram,
                retries=self._session.retries if self._session else 0,
                failures=self._session.failures if self._session else 0,
            )

            if self.event_bus:
                await self.event_bus.publish(
                    Event(
                        name="AgentExecutionFinished",
                        payload={
                            "agent_id": self.descriptor.id,
                            "session_id": str(self._session.session_id) if self._session else None,
                            "status": status,
                            "duration_ms": duration_ms,
                            "cpu_percent": cpu,
                            "ram_mb": ram,
                        },
                        source=f"agent.{self.descriptor.id}",
                    )
                )

    async def pause(self) -> None:
        """Temporarily suspend agent activities."""
        async with self._lock:
            if self._state != AgentState.RUNNING:
                raise RuntimeError(f"Cannot pause agent from state {self._state}")
            await self._on_pause()
            await self._transition_to(AgentState.PAUSED)

    async def resume(self) -> None:
        """Resume agent execution from a paused state."""
        async with self._lock:
            if self._state != AgentState.PAUSED:
                raise RuntimeError(f"Cannot resume agent from state {self._state}")
            await self._on_resume()
            await self._transition_to(AgentState.RUNNING)

    async def cancel(self) -> None:
        """Abort execution immediately."""
        async with self._lock:
            await self._on_cancel()
            await self._transition_to(AgentState.CANCELLED)

    async def cleanup(self) -> None:
        """Release open files, databases, or connection sockets."""
        async with self._lock:
            await self._on_cleanup()
            await self._transition_to(AgentState.UNINITIALIZED)

    async def health_check(self) -> tuple[bool, str]:
        """Verify agent status and dependency access."""
        try:
            return await self._on_health_check()
        except Exception as exc:
            return False, f"Health check threw exception: {exc}"

    # Template hook methods (overridden by sub-agents)
    async def _on_initialize(self) -> None:
        pass

    async def _on_prepare(self) -> None:
        pass

    @abc.abstractmethod
    async def _on_execute(self) -> Any:
        """Abstract execution logic to be overridden by subclasses."""

    async def _on_pause(self) -> None:
        pass

    async def _on_resume(self) -> None:
        pass

    async def _on_cancel(self) -> None:
        pass

    async def _on_cleanup(self) -> None:
        pass

    async def _on_health_check(self) -> tuple[bool, str]:
        return True, "healthy"
