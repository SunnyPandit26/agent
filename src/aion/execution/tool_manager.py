"""ToolManager coordinator orchestrating the full execution lifecycle, sessions, and events."""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import UUID, uuid4

from ..core.event_bus import Event, EventBus
from .cancellation_manager import CancellationManager
from .tool_loader import ToolLoader
from .tool_middleware import (
    tool_cancellation_middleware,
    tool_logging_middleware,
    tool_retry_middleware,
    tool_timeout_middleware,
    tool_validation_middleware,
)
from .tool_models import (
    ToolExecutionContext,
    ToolExecutionResult,
    ToolExecutionSession,
    ToolExecutionStatus,
)
from .tool_monitor import ToolExecutionMonitor
from .tool_permissions import ToolPermissionManager
from .tool_queue import ToolExecutionQueue
from .tool_registry import ToolRegistry
from .tool_validation import ToolExecutionValidator


class ToolManager:
    """The Universal Tool Execution coordinator - coordinates registry, validation, queue, and sessions."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        default_permissions: set[str] | None = None,
        max_queue_concurrency: int = 4,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.execution.tool_manager")

        # Subsystems
        self.registry = ToolRegistry(event_bus=self._event_bus, logger=self._logger)
        self.permission_manager = ToolPermissionManager(
            event_bus=self._event_bus,
            default_allowed=default_permissions,
            logger=self._logger,
        )
        self.validator = ToolExecutionValidator(
            permission_manager=self.permission_manager,
            logger=self._logger,
        )
        self.cancellation_manager = CancellationManager()
        self.monitor = ToolExecutionMonitor(logger=self._logger)
        self.loader = ToolLoader(registry=self.registry, logger=self._logger)
        self.queue = ToolExecutionQueue(
            manager=self,
            max_concurrency=max_queue_concurrency,
            logger=self._logger,
        )

        # Session tracking
        self.sessions: dict[UUID, ToolExecutionSession] = {}

    async def start(self) -> None:
        """Initialize all subsystems and start workers."""
        await self.queue.start()
        self._logger.info("Universal Tool Manager started.")

    async def shutdown(self) -> None:
        """Stop all systems and release resource handles."""
        await self.queue.shutdown()
        for tool in self.registry.list_tools():
            try:
                await tool.cleanup()
            except Exception:
                self._logger.exception("Error cleaning up tool '%s'", tool.descriptor.name)
        self._logger.info("Universal Tool Manager shut down.")

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(self, parent_task: str | None = None) -> UUID:
        """Start a new tool execution tracking session."""
        session_id = uuid4()
        session = ToolExecutionSession(session_id=session_id, parent_task=parent_task)
        self.sessions[session_id] = session
        session.log(f"Session created (parent={parent_task})")
        return session_id

    def get_session(self, session_id: UUID) -> ToolExecutionSession | None:
        """Retrieve the tracking session for an ID."""
        return self.sessions.get(session_id)

    # ------------------------------------------------------------------
    # Tool loader wrappers
    # ------------------------------------------------------------------

    async def load_tools_from_directory(self, dir_path: str) -> None:
        """Load tools from plugins directory and initialize them."""
        tools = await self.loader.load_from_directory(dir_path)
        for tool in tools:
            try:
                await tool.initialize()
                if self._event_bus:
                    await self._event_bus.publish(
                        Event(
                            name="ToolLoaded",
                            payload={
                                "tool_id": str(tool.descriptor.unique_id),
                                "name": tool.descriptor.name,
                            },
                            source="tool_manager",
                        )
                    )
            except Exception:
                self._logger.exception("Failed to initialize loaded tool: %s", tool.descriptor.name)

    # ------------------------------------------------------------------
    # Core execution pipeline
    # ------------------------------------------------------------------

    async def execute(
        self,
        tool_name: str,
        request: dict[str, Any],
        *,
        execution_id: UUID | None = None,
        session_id: UUID | None = None,
        context_overrides: dict[str, Any] | None = None,
    ) -> ToolExecutionResult:
        """Orchestrate the complete tool execution pipeline from validation to telemetry."""
        exec_id = execution_id or uuid4()
        exec_id_str = str(exec_id)
        context_overrides = context_overrides or {}

        # 1. Fetch cancellation token
        cancel_token = self.cancellation_manager.get_token(exec_id)

        # 2. Lookup Tool
        tool = self.registry.get(tool_name)
        if tool is None:
            res = ToolExecutionResult(
                execution_id=exec_id,
                tool_id=tool_name,
                status=ToolExecutionStatus.NOT_IMPLEMENTED,
                error=f"Tool '{tool_name}' is not registered in the system.",
            )
            self._logger.warning("Attempted execution of unregistered tool '%s'.", tool_name)
            return res

        # 3. Build Execution Context
        context = ToolExecutionContext(
            execution_id=exec_id,
            request=request,
            cancellation_token=cancel_token,
            logger=self._logger,
            conversation_context=context_overrides.get("conversation_context", {}),
            memory_context=context_overrides.get("memory_context", {}),
            runtime_context=context_overrides.get("runtime_context", {}),
            configuration=context_overrides.get("configuration", {}),
            telemetry=context_overrides.get("telemetry", {}),
            execution_metadata={"tool_name": tool_name, "session_id": str(session_id) if session_id else ""},
        )

        # 4. Trigger Started Event & Update Session
        session = self.sessions.get(session_id) if session_id else None
        if session:
            session.child_tasks.append(exec_id_str)
            session.log(f"Execution started for tool={tool_name} exec_id={exec_id_str}")

        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="ExecutionStarted",
                    payload={"execution_id": exec_id_str, "tool_name": tool_name, "session_id": str(session_id) if session_id else ""},
                    source="tool_manager",
                )
            )

        # 5. Build Middleware Chain
        #    logging -> timeout -> retry -> cancellation -> validation -> tool.execute
        chain = tool.execute
        chain = tool_validation_middleware(chain, tool, self.validator)
        chain = tool_cancellation_middleware(chain)

        retry_policy = tool.descriptor.retry_policy
        chain = tool_retry_middleware(
            chain,
            max_retries=retry_policy.get("max_retries", 2),
            delay_seconds=retry_policy.get("delay_seconds", 0.5),
            logger=self._logger,
        )
        chain = tool_timeout_middleware(chain, timeout_seconds=tool.descriptor.timeout)
        chain = tool_logging_middleware(chain, logger=self._logger)

        # 6. Execute task
        t0 = time.perf_counter()
        result = await chain(context)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Update telemetry
        retries_used = result.metadata.get("retries_used", 0)
        self.monitor.record_execution(
            tool_name=tool_name,
            result=result,
            elapsed_ms=elapsed_ms,
            retries=retries_used,
        )

        # Update Session status
        if session:
            session.progress = 100.0
            if not result.succeeded:
                session.status = result.status
                if result.error:
                    session.errors.append(result.error)
            session.log(f"Execution finished for tool={tool_name} exec_id={exec_id_str} status={result.status.value}")

        # 7. Publish outcome events
        if self._event_bus:
            event_payload = {
                "execution_id": exec_id_str,
                "tool_name": tool_name,
                "status": result.status.value,
                "duration_ms": elapsed_ms,
            }
            if result.succeeded:
                await self._event_bus.publish(
                    Event(name="ExecutionCompleted", payload=event_payload, source="tool_manager")
                )
            elif result.status == ToolExecutionStatus.CANCELLED:
                await self._event_bus.publish(
                    Event(name="ExecutionCancelled", payload=event_payload, source="tool_manager")
                )
            else:
                event_payload["error"] = result.error or "Unknown execution error"
                await self._event_bus.publish(
                    Event(name="ExecutionFailed", payload=event_payload, source="tool_manager")
                )

        # Cleanup
        self.cancellation_manager.cleanup(exec_id)

        return result
