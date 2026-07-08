"""Dependency injection container for AION core services."""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

from .event_bus import EventBus

T = TypeVar("T")
_MISSING = object()


class ServiceResolutionError(RuntimeError):
    """Base error raised when the container cannot resolve a service."""


class ServiceNotRegisteredError(ServiceResolutionError):
    """Raised when a requested service has not been registered."""


class CircularDependencyError(ServiceResolutionError):
    """Raised when the container detects a dependency cycle."""


class ServiceLifetime(str, Enum):
    """Supported service lifetimes."""

    SINGLETON = "singleton"
    TRANSIENT = "transient"
    SCOPED = "scoped"


@dataclass(slots=True)
class ServiceDescriptor:
    """Describes how a service should be constructed and cached."""

    service_type: type[Any]
    implementation: type[Any] | None = None
    factory: Callable[..., Any] | None = None
    lifetime: ServiceLifetime = ServiceLifetime.TRANSIENT
    instance: Any = field(default=_MISSING, repr=False)

    @property
    def has_instance(self) -> bool:
        """Return whether a cached singleton instance already exists."""

        return self.instance is not _MISSING


class ServiceScope:
    """Represents a scoped resolution boundary backed by the root container."""

    def __init__(self, container: "ServiceContainer") -> None:
        self._container = container
        self._instances: dict[type[Any], Any] = {}
        self._closed = False

    def resolve(self, service_type: type[T]) -> T:
        """Resolve a service within the scope, caching scoped services locally."""

        self._ensure_open()
        return self._container._resolve(service_type, scope=self)  # noqa: SLF001

    def close(self) -> None:
        """Dispose of cached scoped instances."""

        self._instances.clear()
        self._closed = True

    def __enter__(self) -> "ServiceScope":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Service scope is closed.")


class ServiceContainer:
    """Thread-safe dependency injection container for AION."""

    def __init__(self, *, event_bus: EventBus | None = None) -> None:
        self._descriptors: dict[type[Any], ServiceDescriptor] = {}
        self._lock = threading.RLock()
        self._resolution_state = threading.local()
        self._event_bus = event_bus
        if event_bus is not None:
            self.register_instance(EventBus, event_bus)

    def create_scope(self) -> ServiceScope:
        """Create a child scope for scoped service resolution."""

        return ServiceScope(self)

    def register_instance(self, service_type: type[T], instance: T) -> None:
        """Register a pre-built singleton instance for a service."""

        with self._lock:
            self._descriptors[service_type] = ServiceDescriptor(
                service_type=service_type,
                implementation=type(instance),
                lifetime=ServiceLifetime.SINGLETON,
                instance=instance,
            )

    def register_singleton(
        self,
        service_type: type[T],
        *,
        implementation: type[T] | None = None,
        factory: Callable[..., T] | None = None,
    ) -> None:
        """Register a singleton service that is created lazily on first resolve."""

        self._register(service_type, implementation=implementation, factory=factory, lifetime=ServiceLifetime.SINGLETON)

    def register_transient(
        self,
        service_type: type[T],
        *,
        implementation: type[T] | None = None,
        factory: Callable[..., T] | None = None,
    ) -> None:
        """Register a transient service that is constructed on each resolve."""

        self._register(service_type, implementation=implementation, factory=factory, lifetime=ServiceLifetime.TRANSIENT)

    def register_scoped(
        self,
        service_type: type[T],
        *,
        implementation: type[T] | None = None,
        factory: Callable[..., T] | None = None,
    ) -> None:
        """Register a scoped service that is cached within a service scope."""

        self._register(service_type, implementation=implementation, factory=factory, lifetime=ServiceLifetime.SCOPED)

    def override(
        self,
        service_type: type[T],
        *,
        implementation: type[T] | None = None,
        factory: Callable[..., T] | None = None,
        instance: T | object = _MISSING,
        lifetime: ServiceLifetime | None = None,
    ) -> None:
        """Replace a service registration at runtime, typically for testing."""

        with self._lock:
            if instance is not _MISSING:
                self._descriptors[service_type] = ServiceDescriptor(
                    service_type=service_type,
                    implementation=type(instance),
                    lifetime=ServiceLifetime.SINGLETON,
                    instance=instance,
                )
                return

            effective_lifetime = lifetime or self._descriptors.get(
                service_type,
                ServiceDescriptor(service_type=service_type),
            ).lifetime
            self._descriptors[service_type] = ServiceDescriptor(
                service_type=service_type,
                implementation=implementation or service_type,
                factory=factory,
                lifetime=effective_lifetime,
            )

    def resolve(self, service_type: type[T]) -> T:
        """Resolve a service from the root container."""

        return self._resolve(service_type, scope=None)

    def has_service(self, service_type: type[Any]) -> bool:
        """Return whether the service type has been registered."""

        with self._lock:
            return service_type in self._descriptors

    def _register(
        self,
        service_type: type[T],
        *,
        implementation: type[T] | None,
        factory: Callable[..., T] | None,
        lifetime: ServiceLifetime,
    ) -> None:
        with self._lock:
            self._descriptors[service_type] = ServiceDescriptor(
                service_type=service_type,
                implementation=implementation or service_type,
                factory=factory,
                lifetime=lifetime,
            )

    def _resolve(self, service_type: type[T], *, scope: ServiceScope | None) -> T:
        with self._lock:
            descriptor = self._get_descriptor(service_type)
            stack = self._get_resolution_stack()
            if service_type in stack:
                cycle = " -> ".join(self._format_service_name(service) for service in (*stack, service_type))
                raise CircularDependencyError(f"Circular dependency detected: {cycle}")

            if descriptor.lifetime is ServiceLifetime.SINGLETON and descriptor.has_instance:
                return descriptor.instance
            if descriptor.lifetime is ServiceLifetime.SCOPED:
                if scope is None:
                    return self._resolve_with_temp_scope(descriptor)
                if service_type in scope._instances:
                    return scope._instances[service_type]

            stack.append(service_type)
            try:
                created = self._create_instance(descriptor, scope=scope)
                if descriptor.lifetime is ServiceLifetime.SINGLETON:
                    descriptor.instance = created
                elif descriptor.lifetime is ServiceLifetime.SCOPED and scope is not None:
                    scope._instances[service_type] = created
                return created
            finally:
                stack.pop()

    def _resolve_with_temp_scope(self, descriptor: ServiceDescriptor) -> Any:
        temp_scope = ServiceScope(self)
        return self._create_instance(descriptor, scope=temp_scope)

    def _create_instance(self, descriptor: ServiceDescriptor, *, scope: ServiceScope | None) -> Any:
        if descriptor.factory is not None:
            return self._invoke_callable(descriptor.factory, owner=descriptor.service_type, scope=scope)
        implementation = descriptor.implementation
        if implementation is None:
            raise ServiceResolutionError(
                f"Service '{self._format_service_name(descriptor.service_type)}' has no implementation."
            )
        if not inspect.isclass(implementation):
            return self._invoke_callable(implementation, owner=descriptor.service_type, scope=scope)
        return self._construct(implementation, scope=scope)

    def _construct(self, implementation: type[Any], *, scope: ServiceScope | None) -> Any:
        kwargs = self._resolve_callable_arguments(implementation.__init__, owner=implementation, scope=scope)
        return implementation(**kwargs)

    def _invoke_callable(self, factory: Callable[..., Any], *, owner: Any, scope: ServiceScope | None) -> Any:
        kwargs = self._resolve_callable_arguments(factory, owner=owner, scope=scope)
        return factory(**kwargs)

    def _resolve_callable_arguments(self, callable_obj: Callable[..., Any], *, owner: Any, scope: ServiceScope | None) -> dict[str, Any]:
        signature = inspect.signature(callable_obj)
        type_hints = get_type_hints(callable_obj, include_extras=True)
        kwargs: dict[str, Any] = {}

        for parameter_name, parameter in signature.parameters.items():
            if self._should_skip_parameter(parameter_name, parameter):
                continue

            dependency_type = self._dependency_type_for_parameter(owner, parameter_name, parameter, type_hints)
            if dependency_type is None:
                continue

            kwargs[parameter_name] = self._resolve(dependency_type, scope=scope)

        return kwargs

    def _should_skip_parameter(self, parameter_name: str, parameter: inspect.Parameter) -> bool:
        return parameter_name == "self" or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )

    def _dependency_type_for_parameter(
        self,
        owner: Any,
        parameter_name: str,
        parameter: inspect.Parameter,
        type_hints: dict[str, Any],
    ) -> type[Any] | None:
        annotation = type_hints.get(parameter_name, parameter.annotation)
        if annotation is inspect._empty:
            if parameter.default is not inspect._empty:
                return None
            raise ServiceResolutionError(
                f"Cannot resolve parameter '{parameter_name}' for '{self._format_service_name(owner)}' because it is missing a type annotation."
            )

        dependency_type = self._normalize_dependency_type(annotation)
        if dependency_type is None:
            if parameter.default is not inspect._empty:
                return None
            raise ServiceResolutionError(
                f"Cannot resolve parameter '{parameter_name}' for '{self._format_service_name(owner)}' because its annotation is not a concrete service type."
            )

        if self.has_service(dependency_type):
            return dependency_type

        if parameter.default is not inspect._empty:
            return None

        raise ServiceNotRegisteredError(
            f"Service '{self._format_service_name(dependency_type)}' required by '{self._format_service_name(owner)}' is not registered."
        )

    def _get_descriptor(self, service_type: type[Any]) -> ServiceDescriptor:
        descriptor = self._descriptors.get(service_type)
        if descriptor is not None:
            return descriptor

        raise ServiceNotRegisteredError(f"Service '{self._format_service_name(service_type)}' is not registered.")

    def _get_resolution_stack(self) -> list[type[Any]]:
        stack = getattr(self._resolution_state, "stack", None)
        if stack is None:
            stack = []
            self._resolution_state.stack = stack
        return stack

    def _normalize_dependency_type(self, annotation: Any) -> type[Any] | None:
        origin = get_origin(annotation)
        if origin is None:
            return annotation if inspect.isclass(annotation) else None

        if origin is not None and getattr(origin, "__name__", "") == "Annotated":
            return self._normalize_dependency_type(get_args(annotation)[0])

        args = get_args(annotation)
        non_none_args = [arg for arg in args if arg is not type(None)]
        if len(args) != len(non_none_args) and len(non_none_args) == 1 and inspect.isclass(non_none_args[0]):
            return non_none_args[0]

        return None

    def _format_service_name(self, service: Any) -> str:
        if hasattr(service, "__name__"):
            return service.__name__
        return repr(service)
