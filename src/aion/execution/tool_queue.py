"""Priority-based execution queue supporting sequential/parallel workers, delayed execution, and pause/resume."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from .tool_models import ToolExecutionResult, ToolExecutionStatus

if TYPE_CHECKING:
    from .tool_manager import ToolManager


@dataclass(order=True)
class QueueItem:
    """Represents a scheduled item in the PriorityQueue."""

    priority: int
    entry_time: float
    execution_id: UUID = field(compare=False)
    tool_name: str = field(compare=False)
    request: dict[str, Any] = field(compare=False)
    delay_seconds: float = field(default=0.0, compare=False)
    is_background: bool = field(default=False, compare=False)
    context_overrides: dict[str, Any] = field(default_factory=dict, compare=False)


class ToolExecutionQueue:
    """Coordinates tool execution with priority, parallel limits, delay scheduling, and pause/resume."""

    def __init__(
        self,
        manager: ToolManager,
        max_concurrency: int = 4,
        logger: logging.Logger | None = None,
    ) -> None:
        self.manager = manager
        self.max_concurrency = max_concurrency
        self._queue: asyncio.PriorityQueue[QueueItem] = asyncio.PriorityQueue()
        self._logger = logger or logging.getLogger("aion.execution.tool_queue")
        self._paused = False
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._running_executions: dict[UUID, asyncio.Task[Any]] = {}
        self._results: dict[UUID, ToolExecutionResult] = {}
        self._running = False

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def size(self) -> int:
        return self._queue.qsize()

    async def start(self) -> None:
        """Start the background execution workers."""
        if self._running:
            return
        self._running = True
        self._paused = False
        self._resume_event.set()
        for i in range(self.max_concurrency):
            task = asyncio.create_task(
                self._worker_loop(i), name=f"tool-queue-worker-{i}"
            )
            self._worker_tasks.append(task)
        self._logger.info("Started %d tool queue workers.", self.max_concurrency)

    async def shutdown(self) -> None:
        """Shutdown all workers and cancel active executions."""
        self._running = False
        # Cancel queue workers
        for worker in self._worker_tasks:
            worker.cancel()
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
            self._worker_tasks.clear()

        # Cancel active executions
        for exec_id, task in list(self._running_executions.items()):
            task.cancel()
            await self.manager.cancellation_manager.cancel(exec_id)
        self._running_executions.clear()
        self._logger.info("Tool execution queue successfully shut down.")

    def pause(self) -> None:
        """Pause processing of queued items."""
        self._paused = True
        self._resume_event.clear()
        self._logger.info("Tool execution queue PAUSED.")

    def resume(self) -> None:
        """Resume processing of queued items."""
        self._paused = False
        self._resume_event.set()
        self._logger.info("Tool execution queue RESUMED.")

    async def enqueue(
        self,
        tool_name: str,
        request: dict[str, Any],
        *,
        priority: int = 100,
        delay_seconds: float = 0.0,
        is_background: bool = False,
        context_overrides: dict[str, Any] | None = None,
    ) -> UUID:
        """Submit a tool execution task to the priority queue.

        Parameters
        -------
        priority:
            Lower values represent higher priority (e.g. 0 > 100).
        """
        exec_id = uuid4()
        item = QueueItem(
            priority=priority,
            entry_time=time.time(),
            execution_id=exec_id,
            tool_name=tool_name,
            request=request,
            delay_seconds=delay_seconds,
            is_background=is_background,
            context_overrides=context_overrides or {},
        )
        await self._queue.put(item)
        self._logger.info(
            "Enqueued tool task '%s' (id=%s, priority=%d, delay=%.1fs)",
            tool_name,
            exec_id,
            priority,
            delay_seconds,
        )
        return exec_id

    async def cancel(self, execution_id: UUID) -> bool:
        """Cancel an execution by ID if it's currently running or scheduled."""
        # 1. Cancel running execution task
        if execution_id in self._running_executions:
            self._logger.info("Cancelling active execution task: %s", execution_id)
            self._running_executions[execution_id].cancel()
            await self.manager.cancellation_manager.cancel(execution_id)
            return True

        # Note: If it's in the PriorityQueue, we can't easily remove it,
        # but the worker will ignore it if it is cancelled prior to execution.
        await self.manager.cancellation_manager.cancel(execution_id)
        return True

    def get_result(self, execution_id: UUID) -> ToolExecutionResult | None:
        """Get result of a completed or failed task."""
        return self._results.get(execution_id)

    async def wait_for_result(self, execution_id: UUID, timeout: float = 60.0) -> ToolExecutionResult:
        """Wait for a task result to be populated."""
        start = time.time()
        while execution_id not in self._results:
            if time.time() - start > timeout:
                return ToolExecutionResult(
                    execution_id=execution_id,
                    tool_id="unknown",
                    status=ToolExecutionStatus.TIMEOUT,
                    error="Waiting for queue result timed out.",
                )
            await asyncio.sleep(0.05)
        return self._results[execution_id]

    async def _worker_loop(self, worker_id: int) -> None:
        """Worker loop pulling and executing tasks."""
        try:
            while self._running:
                # Support pause/resume
                await self._resume_event.wait()

                # Get next item
                item = await self._queue.get()
                try:
                    # If already cancelled, skip
                    if self.manager.cancellation_manager.is_cancelled(item.execution_id):
                        self._results[item.execution_id] = ToolExecutionResult(
                            execution_id=item.execution_id,
                            tool_id=item.tool_name,
                            status=ToolExecutionStatus.CANCELLED,
                            error="Cancelled in queue.",
                        )
                        continue

                    # Handle delayed execution
                    if item.delay_seconds > 0:
                        await asyncio.sleep(item.delay_seconds)

                    # Execute the task
                    exec_task = asyncio.create_task(
                        self.manager.execute(
                            tool_name=item.tool_name,
                            request=item.request,
                            execution_id=item.execution_id,
                            context_overrides=item.context_overrides,
                        )
                    )
                    self._running_executions[item.execution_id] = exec_task

                    # If not background, wait for it to complete
                    if not item.is_background:
                        res = await exec_task
                        self._results[item.execution_id] = res
                    else:
                        # Background jobs are not awaited by the worker; we store a temporary
                        # status and monitor execution in background.
                        async def monitor_bg(bg_task: asyncio.Task[Any], exec_id: UUID):
                            try:
                                res = await bg_task
                                self._results[exec_id] = res
                            except Exception as e:
                                self._results[exec_id] = ToolExecutionResult(
                                    execution_id=exec_id,
                                    tool_id=item.tool_name,
                                    status=ToolExecutionStatus.FAILED,
                                    error=f"Background execution failed: {e}",
                                )
                            finally:
                                self._running_executions.pop(exec_id, None)

                        asyncio.create_task(monitor_bg(exec_task, item.execution_id))
                        # Still populate temporary success or let it update asynchronously
                        continue

                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self._logger.exception("Error executing task in worker %d", worker_id)
                    self._results[item.execution_id] = ToolExecutionResult(
                        execution_id=item.execution_id,
                        tool_id=item.tool_name,
                        status=ToolExecutionStatus.FAILED,
                        error=f"Worker exception: {e}",
                    )
                finally:
                    self._running_executions.pop(item.execution_id, None)
                    self._queue.task_done()
        except asyncio.CancelledError:
            self._logger.debug("Worker loop %d cancelled.", worker_id)
