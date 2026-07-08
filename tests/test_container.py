"""Tests for the AION dependency injection container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time

import pytest

from aion.core.container import (
    CircularDependencyError,
    ServiceContainer,
    ServiceNotRegisteredError,
)
from aion.core.event_bus import EventBus


class IRepository(ABC):
    """Repository interface used to validate interface registration."""

    @abstractmethod
    def value(self) -> str:
        """Return the repository value."""


class Repository(IRepository):
    """Concrete repository used in container tests."""

    def __init__(self) -> None:
        self._value = "repo"

    def value(self) -> str:
        return self._value


class ServiceLeaf:
    """Leaf dependency used for nested resolution tests."""

    def __init__(self) -> None:
        self.token = object()


class ServiceRoot:
    """Composite service used for nested resolution tests."""

    def __init__(self, leaf: ServiceLeaf, repository: IRepository) -> None:
        self.leaf = leaf
        self.repository = repository


class ServiceA:
    """Circular dependency node A."""

    def __init__(self, service_b: "ServiceB") -> None:
        self.service_b = service_b


class ServiceB:
    """Circular dependency node B."""

    def __init__(self, service_a: ServiceA) -> None:
        self.service_a = service_a


@dataclass
class EventBusConsumer:
    """Service that depends on the existing event bus."""

    event_bus: EventBus


def test_singleton_lifetime_returns_same_instance() -> None:
    """Singleton registration should cache the first resolved instance."""

    container = ServiceContainer()
    container.register_singleton(Repository)

    first = container.resolve(Repository)
    second = container.resolve(Repository)

    assert first is second


def test_transient_lifetime_returns_new_instance_each_time() -> None:
    """Transient registration should create a fresh instance on every resolve."""

    container = ServiceContainer()
    container.register_transient(ServiceLeaf)

    first = container.resolve(ServiceLeaf)
    second = container.resolve(ServiceLeaf)

    assert first is not second


def test_dependency_resolution_uses_constructor_injection() -> None:
    """Constructor parameters should be resolved automatically."""

    container = ServiceContainer()
    container.register_singleton(IRepository, implementation=Repository)
    container.register_transient(ServiceLeaf)
    container.register_transient(ServiceRoot)

    root = container.resolve(ServiceRoot)

    assert isinstance(root.leaf, ServiceLeaf)
    assert root.repository.value() == "repo"


def test_nested_dependency_resolution_works_recursively() -> None:
    """Dependencies of dependencies should be resolved transitively."""

    container = ServiceContainer()
    container.register_singleton(IRepository, implementation=Repository)
    container.register_transient(ServiceLeaf)
    container.register_transient(ServiceRoot)

    root = container.resolve(ServiceRoot)

    assert root.leaf is not None
    assert root.repository is container.resolve(IRepository)


def test_circular_dependency_detection_reports_meaningful_error() -> None:
    """Cycles should fail fast with a readable dependency path."""

    container = ServiceContainer()
    container.register_transient(ServiceA)
    container.register_transient(ServiceB)

    with pytest.raises(CircularDependencyError, match="Circular dependency detected: ServiceA -> ServiceB -> ServiceA"):
        container.resolve(ServiceA)


def test_missing_service_errors_name_the_service() -> None:
    """Missing dependencies should surface a clear registration error."""

    container = ServiceContainer()

    with pytest.raises(ServiceNotRegisteredError, match="Service 'ServiceLeaf' is not registered"):
        container.resolve(ServiceLeaf)


def test_service_override_replaces_cached_singleton_for_tests() -> None:
    """Runtime overrides should replace registrations cleanly."""

    container = ServiceContainer()
    container.register_singleton(IRepository, implementation=Repository)
    original = container.resolve(IRepository)

    class FakeRepository(IRepository):
        def value(self) -> str:
            return "fake"

    container.override(IRepository, instance=FakeRepository())
    replaced = container.resolve(IRepository)

    assert original.value() == "repo"
    assert replaced.value() == "fake"
    assert replaced is not original


def test_container_can_resolve_the_existing_event_bus() -> None:
    """The container should integrate with the event bus as a first-class service."""

    bus = EventBus()
    container = ServiceContainer(event_bus=bus)
    container.register_transient(EventBusConsumer)
    consumer = container.resolve(EventBusConsumer)

    assert consumer.event_bus is bus


def test_thread_safety_for_singleton_resolution() -> None:
    """Concurrent singleton resolution should still create only one instance."""

    container = ServiceContainer()
    calls = 0
    calls_lock = threading.Lock()

    class ThreadSafeService:
        def __init__(self) -> None:
            nonlocal calls
            with calls_lock:
                calls += 1
            time.sleep(0.01)

    container.register_singleton(ThreadSafeService)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: container.resolve(ThreadSafeService), range(16)))

    assert len({id(result) for result in results}) == 1
    assert calls == 1
