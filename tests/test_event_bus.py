"""Tests for the asynchronous AION event bus."""

from __future__ import annotations

import asyncio

from aion.core.event_bus import Event, EventBus, EventPriority


def test_event_bus_dispatches_priority_order() -> None:
    """Higher priority events should dispatch before lower priority ones."""

    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []

        async def handler(event: Event) -> None:
            observed.append(event.name)

        bus.subscribe(handler)
        await bus.publish(Event(name="low"), priority=EventPriority.LOW)
        await bus.publish(Event(name="critical"), priority=EventPriority.CRITICAL)
        await bus.drain()
        await bus.shutdown()
        return observed

    assert asyncio.run(scenario()) == ["critical", "low"]


def test_event_bus_supports_sync_and_async_handlers() -> None:
    """Both synchronous and asynchronous handlers should be accepted."""

    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []

        def sync_handler(event: Event) -> None:
            observed.append(f"sync:{event.name}")

        async def async_handler(event: Event) -> None:
            await asyncio.sleep(0)
            observed.append(f"async:{event.name}")

        bus.subscribe(sync_handler, event_name="ready")
        bus.subscribe(async_handler, event_name="ready")
        await bus.publish(Event(name="ready"))
        await bus.drain()
        await bus.shutdown()
        return observed

    assert asyncio.run(scenario()) == ["sync:ready", "async:ready"]


def test_event_bus_filters_subscriptions() -> None:
    """Event filters should prevent non-matching events from reaching handlers."""

    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []

        def event_filter(event: Event) -> bool:
            return event.payload.get("enabled") is True

        async def handler(event: Event) -> None:
            observed.append(event.name)

        bus.subscribe(handler, event_filter=event_filter)
        await bus.publish(Event(name="ignored", payload={"enabled": False}))
        await bus.publish(Event(name="accepted", payload={"enabled": True}))
        await bus.drain()
        await bus.shutdown()
        return observed

    assert asyncio.run(scenario()) == ["accepted"]


def test_event_bus_shutdown_is_graceful() -> None:
    """Shutdown should wait for queued events to complete before exiting."""

    async def scenario() -> tuple[list[str], bool]:
        bus = EventBus()
        observed: list[str] = []

        async def handler(event: Event) -> None:
            await asyncio.sleep(0)
            observed.append(event.name)

        bus.subscribe(handler)
        await bus.publish(Event(name="work"))
        await bus.shutdown()
        return observed, bus.is_running

    observed, is_running = asyncio.run(scenario())
    assert observed == ["work"]
    assert is_running is False
