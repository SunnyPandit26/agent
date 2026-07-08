"""Execution Queue — serialises concurrent inference requests.

Prevents multiple heavy model loads from happening simultaneously by
queuing requests that cannot be served immediately.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .models import CapabilityRequest, InferenceQueueItem, InferenceResult, InferenceStatus
from .settings import SchedulerSettings


class ExecutionQueueFullError(RuntimeError):
    """Raised when the queue is at capacity and cannot accept new requests."""


@dataclass(slots=True)
class ExecutionQueue:
    """Serialises inbound inference requests under a configurable concurrency limit.

    Usage::

        queue = ExecutionQueue(settings=scheduler_settings, inference_fn=infer)
        await queue.start()
        result = await queue.submit(request)
        await queue.stop()
    """

    settings: SchedulerSettings
    inference_fn: object  # Callable[[CapabilityRequest], Awaitable[InferenceResult]]
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.queue")
    )
    _queue: asyncio.Queue = field(init=False, repr=False)
    _worker_task: asyncio.Task | None = field(default=None, init=False, repr=False)
    _started: asyncio.Event = field(init=False, repr=False)
    _depth: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._queue = asyncio.Queue(maxsize=self.settings.max_queue_size)
        self._started = asyncio.Event()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._worker_task = asyncio.create_task(
            self._worker(), name="aion-inference-queue"
        )
        await self._started.wait()
        self._logger.info(
            "Execution Queue started (max_queue_size=%d)", self.settings.max_queue_size
        )

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._logger.info("Execution Queue stopped.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def depth(self) -> int:
        """Number of requests currently waiting in the queue."""
        return self._depth

    async def submit(self, request: CapabilityRequest) -> InferenceResult:
        """Submit a request and wait for its result.

        Raises :class:`ExecutionQueueFullError` if the queue is at capacity.
        """
        if self._queue.full():
            self._logger.warning(
                "Execution queue full (max=%d) — rejecting request_id=%s",
                self.settings.max_queue_size,
                request.request_id,
            )
            raise ExecutionQueueFullError(
                f"Inference queue is full ({self.settings.max_queue_size} pending). "
                "Try again shortly."
            )

        loop = asyncio.get_running_loop()
        future: asyncio.Future[InferenceResult] = loop.create_future()
        item = InferenceQueueItem(
            request=request,
            model_name="",  # resolved by inference manager
            future=future,
        )
        self._depth += 1
        await self._queue.put(item)
        self._logger.debug(
            "Queued request_id=%s capability='%s' queue_depth=%d",
            request.request_id,
            request.capability,
            self._depth,
        )
        return await future

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    async def _worker(self) -> None:
        self._started.set()
        try:
            while True:
                item: InferenceQueueItem = await self._queue.get()
                try:
                    wait_seconds = item.wait_seconds
                    if wait_seconds > 5.0:
                        self._logger.warning(
                            "Request request_id=%s waited %.1fs in queue.",
                            item.request.request_id,
                            wait_seconds,
                        )
                    import asyncio as _asyncio
                    result = await self.inference_fn(item.request)  # type: ignore[operator]
                    if not item.future.done():
                        item.future.set_result(result)
                except asyncio.CancelledError:
                    if not item.future.done():
                        item.future.set_result(
                            InferenceResult(
                                request_id=item.request.request_id,
                                status=InferenceStatus.CANCELLED,
                                capability=item.request.capability,
                                error="Queue worker was cancelled.",
                            )
                        )
                    raise
                except Exception as exc:
                    self._logger.exception(
                        "Queue worker error for request_id=%s", item.request.request_id
                    )
                    if not item.future.done():
                        item.future.set_result(
                            InferenceResult(
                                request_id=item.request.request_id,
                                status=InferenceStatus.FAILED,
                                capability=item.request.capability,
                                error=str(exc),
                            )
                        )
                finally:
                    self._depth -= 1
                    self._queue.task_done()
        except asyncio.CancelledError:
            pass
