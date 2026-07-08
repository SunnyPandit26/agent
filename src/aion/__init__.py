"""AION public package interface."""

from .app import AionApp
from .config.settings import RuntimeSettings
from .core import (
	CircularDependencyError,
	Event,
	EventBus,
	EventPriority,
	ServiceContainer,
	ServiceDescriptor,
	ServiceLifetime,
	ServiceNotRegisteredError,
	ServiceResolutionError,
	ServiceScope,
)
from .brain import BrainModule, BrainService
from .core.registry import ModuleRegistry
from .voice import VoiceModule

__all__ = [
	"AionApp",
	"CircularDependencyError",
	"Event",
	"EventBus",
	"EventPriority",
	"ModuleRegistry",
	"RuntimeSettings",
	"ServiceContainer",
	"ServiceDescriptor",
	"ServiceLifetime",
	"ServiceNotRegisteredError",
	"ServiceResolutionError",
	"ServiceScope",
	"BrainModule",
	"BrainService",
	"VoiceModule",
]

