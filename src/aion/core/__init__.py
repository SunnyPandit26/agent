"""Core runtime primitives for AION."""

from .container import (
	CircularDependencyError,
	ServiceContainer,
	ServiceDescriptor,
	ServiceLifetime,
	ServiceNotRegisteredError,
	ServiceResolutionError,
	ServiceScope,
)
from .event_bus import Event, EventBus, EventPriority
from .module import LifecycleModule, ModuleInfo
from .registry import ModuleRegistry

__all__ = [
	"CircularDependencyError",
	"Event",
	"EventBus",
	"EventPriority",
	"LifecycleModule",
	"ModuleInfo",
	"ModuleRegistry",
	"ServiceContainer",
	"ServiceDescriptor",
	"ServiceLifetime",
	"ServiceNotRegisteredError",
	"ServiceResolutionError",
	"ServiceScope",
]

