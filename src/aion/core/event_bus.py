"""Asynchronous event bus for AION core services."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from itertools import count
from typing import Any, TypeAlias
from uuid import UUID, uuid4


EventPayload: TypeAlias = dict[str, Any]
EventFilter: TypeAlias = Callable[["Event"], bool]
EventHandler: TypeAlias = Callable[["Event"], Awaitable[None] | None]


class EventPriority(IntEnum):
    """Priority levels for queued events."""

    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3


@dataclass(frozen=True, slots=True)
class Event:
    """Represents one domain event flowing through the bus."""

    name: str
    payload: EventPayload = field(default_factory=dict)
    source: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True, slots=True)
class Subscription:
    """Represents a registered event subscription."""

    id: UUID
    order: int
    event_name: str | None
    handler: EventHandler
    priority: EventPriority
    event_filter: EventFilter | None = None


@dataclass(order=True, frozen=True, slots=True)
class PublishedEvent:
    """Internal queue payload for prioritized event dispatch."""

    priority: EventPriority
    order: int
    event: Event = field(compare=False)


class EventBus:
    """Priority-based asynchronous event bus with filtered subscriptions."""

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger(__name__)
        self._queue: asyncio.PriorityQueue[PublishedEvent] = asyncio.PriorityQueue()
        self._subscriptions: dict[UUID, Subscription] = {}
        self._subscription_sequence = count()
        self._sequence = count()
        self._worker_task: asyncio.Task[None] | None = None
        self._started = asyncio.Event()
        self._stopped = asyncio.Event()
        self._shutdown_requested = False

    @property
    def is_running(self) -> bool:
        """Return whether the bus worker is currently active."""

        return self._worker_task is not None and not self._worker_task.done()

    async def start(self) -> None:
        """Start the background dispatch worker."""

        if self.is_running:
            return
        if self._shutdown_requested:
            raise RuntimeError("Event bus cannot be restarted after shutdown.")

        self._worker_task = asyncio.create_task(self._run_worker(), name="aion-event-bus")
        await self._started.wait()

    async def shutdown(self) -> None:
        """Request graceful shutdown and drain the pending queue."""

        if self._shutdown_requested:
            if self._worker_task is not None:
                await self._worker_task
            return

        self._shutdown_requested = True
        if self._worker_task is None:
            self._stopped.set()
            return

        await self._queue.put(
            PublishedEvent(
                priority=EventPriority.LOW,
                order=next(self._sequence),
                event=Event(name="__shutdown__"),
            )
        )
        await self._worker_task

    def subscribe(
        self,
        handler: EventHandler,
        *,
        event_name: str | None = None,
        priority: EventPriority = EventPriority.NORMAL,
        event_filter: EventFilter | None = None,
    ) -> UUID:
        """Register an event handler and return its subscription id."""

        subscription_id = uuid4()
        self._subscriptions[subscription_id] = Subscription(
            id=subscription_id,
            order=next(self._subscription_sequence),
            event_name=event_name,
            handler=handler,
            priority=priority,
            event_filter=event_filter,
        )
        self._logger.debug(
            "Subscribed handler %s to event=%s priority=%s",
            subscription_id,
            event_name,
            priority.name,
        )
        return subscription_id

    def unsubscribe(self, subscription_id: UUID) -> bool:
        """Remove a subscription by id and return whether it existed."""

        removed = self._subscriptions.pop(subscription_id, None)
        if removed is None:
            return False
        self._logger.debug("Unsubscribed handler %s", subscription_id)
        return True

    async def publish(
        self,
        event: Event,
        *,
        priority: EventPriority = EventPriority.NORMAL,
    ) -> None:
        """Queue an event for prioritized dispatch."""

        if self._shutdown_requested:
            raise RuntimeError("Event bus is shut down.")
        if not self.is_running:
            await self.start()

        sequence = next(self._sequence)
        await self._queue.put(PublishedEvent(priority=priority, order=sequence, event=event))
        self._logger.debug("Published event %s with priority %s", event.name, priority.name)

    async def drain(self) -> None:
        """Wait until all queued events are processed."""

        await self._queue.join()

    async def _run_worker(self) -> None:
        self._started.set()
        try:
            while True:
                published_event = await self._queue.get()
                try:
                    if self._shutdown_requested and published_event.event.name == "__shutdown__":
                        self._logger.debug("Shutdown marker received")
                        return
                    await self._dispatch(published_event.event)
                finally:
                    self._queue.task_done()
        except asyncio.CancelledError:
            self._logger.debug("Event bus worker cancelled")
            raise
        finally:
            self._stopped.set()

    async def _dispatch(self, event: Event) -> None:
        subscriptions = [
            subscription
            for subscription in self._subscriptions.values()
            if subscription.event_name in (None, event.name)
            and (subscription.event_filter(event) if subscription.event_filter is not None else True)
        ]
        subscriptions.sort(key=lambda subscription: (subscription.priority, subscription.order))

        if not subscriptions:
            self._logger.debug("No subscribers matched event %s", event.name)
            return

        self._logger.debug("Dispatching event %s to %d subscribers", event.name, len(subscriptions))
        for subscription in subscriptions:
            await self._invoke_handler(subscription, event)

    async def _invoke_handler(self, subscription: Subscription, event: Event) -> None:
        try:
            result = subscription.handler(event)
            if inspect.isawaitable(result):
                await result
        except Exception:  # pragma: no cover - logging path verified by behavior tests
            self._logger.exception(
                "Event handler failure for event=%s subscription=%s",
                event.name,
                subscription.id,
            )
